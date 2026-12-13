from pathlib import Path

import pytest
import yaml

from src.make_report import ReportBuildError, build_report


ROOT = Path(__file__).resolve().parents[1]


def _completed_report_text(path: Path) -> Path:
    content = yaml.safe_load((ROOT / "reports" / "report_text.yaml").read_text(encoding="utf-8"))
    content["cover"]["project_title"] = "Committed Artifact Report"
    content["cover"]["domain"] = "Mortgage application estimates"
    for key in content["text"]:
        content["text"][key] = f"Test prose for the {key.replace('_', ' ')} section."
    for key in content["captions"]:
        content["captions"][key] = f"Test caption for {key.replace('_', ' ')}."
    path.write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")
    return path


def test_report_pdf_builds_from_committed_artifacts(tmp_path: Path) -> None:
    text_path = _completed_report_text(tmp_path / "report_text.yaml")
    output_path = tmp_path / "report.pdf"

    result_path, pages = build_report(
        text_path=text_path,
        output_path=output_path,
        local_config=False,
    )

    assert result_path == output_path
    assert pages > 0
    assert output_path.read_bytes().startswith(b"%PDF-")


def test_report_stops_when_required_yaml_text_is_blank(tmp_path: Path) -> None:
    content = yaml.safe_load((ROOT / "reports" / "report_text.yaml").read_text(encoding="utf-8"))
    content["text"]["summary"] = ""
    text_path = tmp_path / "blank_report_text.yaml"
    text_path.write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")
    with pytest.raises(ReportBuildError, match=r"text\.summary"):
        build_report(
            text_path=text_path,
            output_path=tmp_path / "must_not_exist.pdf",
            local_config=False,
        )
    assert not (tmp_path / "must_not_exist.pdf").exists()
