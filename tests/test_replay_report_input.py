import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("replay_report", ROOT / "scripts" / "real2sim" / "replay_report.py")
REPORT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REPORT)


@pytest.mark.parametrize(
    ("input_text", "message"),
    [
        ('{"summary": {}}\n{bad json\n', "line 2: invalid JSON"),
        ("[]\n", "line 1: expected a JSON object"),
        ("{}\n", "line 1: missing required fields"),
        (
            '{"real_final_coverage":1.1,"sim_final_coverage":0.5,"real_success":false,'
            '"sim_success":false,"final_position_error_cm":0.1,"final_yaw_error_deg":0.2}\n',
            "line 1: real_final_coverage must be between 0 and 1",
        ),
        (
            '{"real_final_coverage":0.5,"sim_final_coverage":0.5,"real_success":false,'
            '"sim_success":false,"final_position_error_cm":-0.1,"final_yaw_error_deg":0.2}\n',
            "line 1: final_position_error_cm must not be negative",
        ),
        (
            '{"real_final_coverage":0.5,"sim_final_coverage":0.5,"real_success":"false",'
            '"sim_success":false,"final_position_error_cm":0.1,"final_yaw_error_deg":0.2}\n',
            "line 1: real_success must be a boolean",
        ),
        (
            '{"real_final_coverage":NaN,"sim_final_coverage":0.5,"real_success":false,'
            '"sim_success":false,"final_position_error_cm":0.1,"final_yaw_error_deg":0.2}\n',
            "line 1: real_final_coverage must be a finite number",
        ),
    ],
)
def test_main_reports_invalid_jsonl_without_writing_outputs(tmp_path, capsys, input_text, message):
    source, output, plot = tmp_path / "invalid.jsonl", tmp_path / "report.json", tmp_path / "plot.png"
    source.write_text(input_text, encoding="utf-8")
    assert REPORT.main([str(source), "--out", str(output), "--plot", str(plot)]) == 2
    assert message in capsys.readouterr().err
    assert not output.exists() and not plot.exists()


def test_load_rows_ignores_summary_and_keeps_valid_episode(tmp_path):
    row = {
        "real_final_coverage": 0.5,
        "sim_final_coverage": 0.6,
        "real_success": False,
        "sim_success": True,
        "final_position_error_cm": 1.2,
        "final_yaw_error_deg": 3.4,
    }
    source = tmp_path / "valid.jsonl"
    source.write_text(json.dumps(row) + "\n" + json.dumps({"summary": {"episodes": 1}}) + "\n", encoding="utf-8")
    assert REPORT.load_rows(source) == [row]
