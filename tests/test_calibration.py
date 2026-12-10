import json

import polars as pl
import pytest

from src.eval.calibration import export_distributions, question_fingerprint, reject_calibration_overlap


def test_final_test_rejects_reserved_normalized_question(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"excluded_from_final_test": [question_fingerprint("A question")]}))
    with pytest.raises(ValueError, match="reserved"):
        reject_calibration_overlap([" Ａ  question "], manifest)
    reject_calibration_overlap(["A different question"], manifest)


def test_calibration_reports_prioritize_observed_logprobs(tmp_path):
    steps = pl.DataFrame({
        "task_id": ["1", "1", "2"],
        "policy_name": ["static_hier", "ours", "ours"],
        "relay_score_m": [0.2, 0.8, 0.9],
        "mean_token_logprob": [-0.4, -0.1, None],
        "gravity_shift_delta_i": [3.0, 4.0, 6.0],
    })
    export_distributions(steps, tmp_path, tau_relay=0.72, tau_gravity=3.5)
    data = json.loads((tmp_path / "calibration_distribution.json").read_text())
    assert data["relay_score_m"]["policies"]["ours"]["scored_reports"] == 1
    assert data["gravity_shift_delta_i"]["policies"]["ours"]["at_or_above_threshold"] == 2
    assert (tmp_path / "calibration_histograms.png").is_file()
