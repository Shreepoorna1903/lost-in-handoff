"""Offline checks for the paired statistics (handoff.stats) and compare_eval's comparison plan."""

import pytest

from compare_eval import plan
from handoff import stats as S


def test_newcombe_method_10_matches_published_examples():
    # Newcombe (1998), Statistics in Medicine 17:2635-2650, Table II, method 10
    assert S.paired_diff_ci(S.Paired(36, 12, 2, 0)) == pytest.approx((0.0569, 0.3404), abs=5e-4)
    assert S.paired_diff_ci(S.Paired(41, 9, 0, 0)) == pytest.approx((0.0711, 0.3084), abs=5e-4)


def test_paired_ci_edge_cases():
    assert S.paired_diff_ci(S.Paired(0, 0, 0, 0)) == (0.0, 0.0)
    lo, hi = S.paired_diff_ci(S.Paired(0, 30, 0, 0))  # X solves everything, Y nothing
    assert -1.0 <= lo < 1.0 and hi == 1.0
    lo, hi = S.paired_diff_ci(S.Paired(10, 0, 0, 10))  # identical outcomes: interval around 0
    assert lo < 0 < hi and lo == pytest.approx(-hi)


def test_mcnemar_exact():
    assert S.mcnemar_exact(0, 0) == 1.0
    assert S.mcnemar_exact(3, 3) == 1.0
    assert S.mcnemar_exact(0, 5) == pytest.approx(2 / 32)
    assert S.mcnemar_exact(1, 10) == pytest.approx(2 * 12 / 2 ** 11)
    assert S.mcnemar_exact(10, 1) == S.mcnemar_exact(1, 10)


def test_holm():
    assert S.holm([0.01, 0.04, 0.03, 0.2]) == pytest.approx([0.04, 0.09, 0.09, 0.2])
    assert S.holm([0.5, 0.6]) == [1.0, 1.0]  # capped at 1
    assert S.holm([]) == []


def test_pair_uses_shared_keys_only():
    x = {("0", 0): True, ("1", 0): True, ("2", 0): False, ("3", 0): False, ("9", 0): True}
    y = {("0", 0): True, ("1", 0): False, ("2", 0): True, ("3", 0): False}
    assert S.pair(x, y) == S.Paired(1, 1, 1, 1)


def test_plan_pairs_each_condition_with_its_baseline():
    conds = {"single-clean", "clean-D0", "clean-D3", "F2-D0", "F2-D3", "S-clean-D0", "S-F2-D0", "F4-D5"}
    got = set(plan(conds))
    assert got == {
        ("topology", "single-clean", "clean-D0"),
        ("fault", "F2-D0", "clean-D0"), ("fault", "F2-D3", "clean-D3"), ("fault", "S-F2-D0", "S-clean-D0"),
        ("defense", "clean-D3", "clean-D0"), ("defense", "F2-D3", "F2-D0"),
        ("format", "S-clean-D0", "clean-D0"), ("format", "S-F2-D0", "F2-D0"),
    }  # F4-D5 has neither clean-D5 nor F4-D0 here, so it is never compared


def test_plan_compares_recovery_with_its_blocking_defense():
    conds = {"clean-D0", "clean-D2", "clean-D2R", "F2-D0", "F2-D2", "F2-D2R", "F4-D2R"}
    got = plan(conds)
    assert ("recovery", "clean-D2R", "clean-D2") in got and ("recovery", "F2-D2R", "F2-D2") in got
    assert ("fault", "F2-D2R", "clean-D2R") in got and ("defense", "F2-D2R", "F2-D0") in got
    assert not any(x == "F4-D2R" and fam == "recovery" for fam, x, _ in got)  # no F4-D2 run
    assert [fam for fam, _, _ in got][-2:] == ["recovery", "recovery"]  # recovery family comes last


def test_comma_joined_folders_are_one_model(tmp_path, monkeypatch):
    """D2R ran on another cluster: its folder joins the main one and pairs with D2 by task."""
    import json

    import compare_eval
    from compare_eval import compare

    monkeypatch.setattr(compare_eval.M, "success", lambda r: r["success"])
    monkeypatch.setattr(compare_eval.M, "condition_name", lambda r: r["condition_name"])

    def save(folder, cond, task, ok):
        d = tmp_path / folder / cond
        d.mkdir(parents=True, exist_ok=True)
        rec = {"task_id": task, "trial": 0, "condition_name": cond, "status": "ok",
               "success": ok, "diff_vs_gold": None}
        (d / f"task{task}__trial0.json").write_text(json.dumps(rec))

    for t in range(4):
        save("delta/qwen3-8b", "F4-D2", t, t == 0)
        save("explorer/qwen3-8b", "F4-D2R", t, t < 3)
    rows = compare([f"{tmp_path / 'delta/qwen3-8b'},{tmp_path / 'explorer/qwen3-8b'}"])
    rec = [r for r in rows if r["family"] == "recovery"]
    assert len(rec) == 1 and rec[0]["model"] == "qwen3-8b"
    assert (rec[0]["x"], rec[0]["y"], rec[0]["n"], rec[0]["only_x"], rec[0]["only_y"]) == ("F4-D2R", "F4-D2", 4, 2, 0)
