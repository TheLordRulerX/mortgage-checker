"""Build the project PDF from committed artifacts and report_text.yaml."""

from __future__ import annotations

import base64
import io
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
import xml.sax.saxutils as saxutils

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml
from packaging.requirements import Requirement
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import (
    Flowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
TEXT_PATH = REPORTS / "report_text.yaml"
LOCAL_CONFIG_PATH = REPORTS / "report_config.local.yaml"
OUTPUT_PATH = REPORTS / "report.pdf"

METRICS = ("accuracy", "precision", "recall", "f1", "pr_auc", "roc_auc")
TECHNOLOGY_PACKAGES = (
    ("Jupyter", "jupyter"),
    ("Pandas", "pandas"),
    ("scikit-learn", "scikit-learn"),
    ("LightGBM", "lightgbm"),
    ("SHAP", "shap"),
    ("FastAPI", "fastapi"),
    ("Uvicorn", "uvicorn"),
    ("Streamlit", "streamlit"),
    ("Matplotlib", "matplotlib"),
    ("ReportLab", "reportlab"),
    ("PyYAML", "pyyaml"),
    ("joblib", "joblib"),
    ("KaggleHub", "kagglehub"),
    ("Requests", "requests"),
    ("HTTPX", "httpx"),
    ("pytest", "pytest"),
)
class ReportBuildError(ValueError):
    """An input is missing, incomplete, or inconsistent with the report."""


@dataclass(frozen=True)
class LocalConfig:
    author_names: tuple[str, ...] = ()
    extra_cover_lines: tuple[str, ...] = ()
    date: str | None = None
    separate_cover_page: bool = False
    max_pages: int | None = None


class ArchitectureDiagram(Flowable):
    """Draw the input-to-interface flow with ReportLab primitives."""

    def __init__(self, width: float):
        super().__init__()
        self.width = width
        self.height = 94

    def draw(self) -> None:
        labels = (
            ("Input", "User estimates"),
            ("Preprocessing", "src/features.py"),
            ("Model", "models/model.joblib"),
            ("Output", "FastAPI /predict"),
            ("GUI", "Streamlit"),
        )
        gap = 12
        box_width = (self.width - gap * 4) / 5
        box_height = 48
        y = 25
        self.canv.setLineWidth(0.8)
        self.canv.setStrokeColor(colors.HexColor("#4B5563"))
        self.canv.setFillColor(colors.HexColor("#F4F6F8"))

        for index, (heading, detail) in enumerate(labels):
            x = index * (box_width + gap)
            self.canv.roundRect(x, y, box_width, box_height, 4, stroke=1, fill=1)
            self.canv.setFillColor(colors.HexColor("#1F2937"))
            self.canv.setFont("Times-Bold", 9)
            self.canv.drawCentredString(x + box_width / 2, y + 30, heading)
            self.canv.setFont("Times-Roman", 7)
            self.canv.drawCentredString(x + box_width / 2, y + 16, detail)
            self.canv.setFillColor(colors.HexColor("#F4F6F8"))
            if index < len(labels) - 1:
                start_x = x + box_width + 2
                end_x = start_x + gap - 4
                center_y = y + box_height / 2
                self.canv.setStrokeColor(colors.HexColor("#4B5563"))
                self.canv.line(start_x, center_y, end_x, center_y)
                self.canv.line(end_x - 4, center_y + 3, end_x, center_y)
                self.canv.line(end_x - 4, center_y - 3, end_x, center_y)


class AnnotatedScreenshot(Flowable):
    """Place a committed screenshot with a numbered marker overlay."""

    def __init__(self, image_path: Path, marker: int, max_width: float, max_height: float):
        super().__init__()
        self.image_path = image_path
        self.marker = marker
        reader = ImageReader(str(image_path))
        source_width, source_height = reader.getSize()
        scale = min(max_width / source_width, max_height / source_height)
        self.width = source_width * scale
        self.height = source_height * scale

    def draw(self) -> None:
        self.canv.drawImage(
            ImageReader(str(self.image_path)),
            0,
            0,
            width=self.width,
            height=self.height,
            preserveAspectRatio=True,
            mask="auto",
        )
        radius = 10
        x = radius + 8
        y = self.height - radius - 8
        self.canv.setFillColor(colors.HexColor("#17324D"))
        self.canv.circle(x, y, radius, stroke=0, fill=1)
        self.canv.setFillColor(colors.white)
        self.canv.setFont("Times-Bold", 10)
        self.canv.drawCentredString(x, y - 3.5, str(self.marker))


def _required_file(path: Path) -> Path:
    if not path.is_file():
        try:
            shown = path.relative_to(ROOT).as_posix()
        except ValueError:
            shown = str(path)
        raise ReportBuildError(f"Required file is missing: {shown}")
    return path


def _read_yaml(path: Path) -> dict[str, Any]:
    _required_file(path)
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ReportBuildError(f"Invalid YAML in {path.relative_to(ROOT)}: {error}") from error
    if not isinstance(value, dict):
        raise ReportBuildError(f"{path.relative_to(ROOT)} must contain a YAML mapping.")
    return value


def _nonempty_text(mapping: dict[str, Any], key: str, location: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ReportBuildError(f"Required text field is missing or empty: {location}.{key}")
    return value.strip()


def _screenshot_paths() -> list[Path]:
    directory = REPORTS / "screenshots"
    if not directory.is_dir():
        raise ReportBuildError("Required directory is missing: reports/screenshots")
    paths = sorted(directory.glob("*.png"))
    if len(paths) < 3:
        raise ReportBuildError(
            f"Expected at least three PNG screenshots in reports/screenshots; found {len(paths)}."
        )
    return paths


def _validate_report_text(path: Path) -> tuple[dict[str, Any], dict[str, str], dict[str, str]]:
    data = _read_yaml(path)
    cover_data = data.get("cover")
    text_data = data.get("text")
    captions_data = data.get("captions")
    if not isinstance(cover_data, dict):
        raise ReportBuildError("Required YAML mapping is missing: cover")
    if not isinstance(text_data, dict):
        raise ReportBuildError("Required YAML mapping is missing: text")
    if not isinstance(captions_data, dict):
        raise ReportBuildError("Required YAML mapping is missing: captions")

    cover = {
        key: _nonempty_text(cover_data, key, "cover")
        for key in ("project_title", "domain")
    }
    text = {
        key: _nonempty_text(text_data, key, "text")
        for key in (
            "summary",
            "technology_explanations",
            "dataset_source",
            "preprocessing",
            "model_algorithm",
            "training_process",
            "architecture",
            "results_notes",
            "fairness",
            "limitations",
        )
    }
    screenshot_paths = _screenshot_paths()
    captions = {
        image_path.stem: _nonempty_text(captions_data, image_path.stem, "captions")
        for image_path in screenshot_paths
    }

    repository_url = _nonempty_text(data, "repository_url", "root")
    parsed_url = urlparse(repository_url)
    if parsed_url.scheme != "https" or not parsed_url.netloc:
        raise ReportBuildError("repository_url must be a full HTTPS URL.")

    visible_text = " ".join([*cover.values(), *text.values(), *captions.values(), repository_url])
    if re.search(r"\b(university|course)\b", visible_text, flags=re.IGNORECASE):
        raise ReportBuildError("Report text must not mention a university or course.")
    return {"cover": cover, "repository_url": repository_url}, text, captions


def _load_local_config(path: Path | None) -> LocalConfig:
    if path is None or not path.exists():
        return LocalConfig()
    data = _read_yaml(path)
    allowed = {
        "author_names",
        "extra_cover_lines",
        "date",
        "separate_cover_page",
        "max_pages",
    }
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ReportBuildError(f"Unknown report_config.local.yaml keys: {', '.join(unknown)}")

    def string_list(key: str) -> tuple[str, ...]:
        value = data.get(key, [])
        if not isinstance(value, list) or any(not isinstance(item, str) or not item.strip() for item in value):
            raise ReportBuildError(f"Local config '{key}' must be a list of non-empty strings.")
        return tuple(item.strip() for item in value)

    date_value = data.get("date")
    if date_value is not None and (not isinstance(date_value, (str,)) and not hasattr(date_value, "isoformat")):
        raise ReportBuildError("Local config 'date' must be text or a YAML date.")
    date_text = date_value.isoformat() if hasattr(date_value, "isoformat") else date_value

    separate = data.get("separate_cover_page", False)
    if not isinstance(separate, bool):
        raise ReportBuildError("Local config 'separate_cover_page' must be true or false.")

    max_pages = data.get("max_pages")
    if max_pages is not None and (isinstance(max_pages, bool) or not isinstance(max_pages, int) or max_pages < 1):
        raise ReportBuildError("Local config 'max_pages' must be a positive integer or null.")

    additional_text = " ".join((*string_list("author_names"), *string_list("extra_cover_lines"), date_text or ""))
    if re.search(r"\b(university|course)\b", additional_text, flags=re.IGNORECASE):
        raise ReportBuildError("Local cover text must not mention a university or course.")
    return LocalConfig(
        author_names=string_list("author_names"),
        extra_cover_lines=string_list("extra_cover_lines"),
        date=date_text,
        separate_cover_page=separate,
        max_pages=max_pages,
    )


def _read_json(path: Path) -> dict[str, Any]:
    _required_file(path)
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ReportBuildError(f"Invalid JSON in {path.relative_to(ROOT)}: {error}") from error
    if not isinstance(result, dict):
        raise ReportBuildError(f"{path.relative_to(ROOT)} must contain a JSON object.")
    return result


def _load_metrics(selected_model: str) -> tuple[pd.DataFrame, list[int]]:
    metrics_path = _required_file(REPORTS / "metrics.csv")
    summary_path = _required_file(REPORTS / "metrics_summary.csv")
    metrics = pd.read_csv(metrics_path)
    summary = pd.read_csv(summary_path)

    missing = {"seed", "model", *METRICS} - set(metrics.columns)
    if missing:
        raise ReportBuildError(f"reports/metrics.csv is missing columns: {', '.join(sorted(missing))}")
    missing = {"model", *METRICS} - set(summary.columns)
    if missing:
        raise ReportBuildError(
            f"reports/metrics_summary.csv is missing columns: {', '.join(sorted(missing))}"
        )

    seeds = sorted(int(value) for value in metrics["seed"].dropna().unique())
    if len(seeds) != 5:
        raise ReportBuildError(
            f"Expected metrics from exactly five runs in reports/metrics.csv; found {len(seeds)}."
        )
    model_names = [str(value) for value in summary["model"].tolist()]
    for name in model_names:
        if name.startswith("Final:"):
            continue
        matching = metrics.loc[metrics["model"].eq(name)]
        if matching["seed"].nunique() != 5:
            raise ReportBuildError(f"Expected five recorded runs for model '{name}'.")
        row = summary.loc[summary["model"].eq(name)]
        if len(row) != 1:
            raise ReportBuildError(f"Expected one summary row for model '{name}'.")
        for metric in METRICS:
            mean, std = _parse_mean_std(row.iloc[0][metric], f"{name}.{metric}")
            values = pd.to_numeric(matching[metric], errors="coerce")
            if values.isna().any():
                raise ReportBuildError(f"Non-numeric values in reports/metrics.csv: {name}.{metric}")
            actual_mean = float(values.mean())
            actual_std = float(values.std(ddof=1))
            if abs(mean - actual_mean) > 0.00051 or abs(std - actual_std) > 0.00051:
                raise ReportBuildError(
                    f"metrics_summary.csv does not match the five raw runs for {name}.{metric}."
                )
    if selected_model not in model_names:
        raise ReportBuildError(f"Selected model '{selected_model}' is missing from metrics_summary.csv.")
    return summary, seeds


def _parse_mean_std(value: Any, field: str) -> tuple[float, float]:
    if not isinstance(value, str) or "±" not in value:
        raise ReportBuildError(f"Expected a 'mean ± standard deviation' value in metrics_summary.csv: {field}")
    try:
        mean_text, std_text = value.split("±", maxsplit=1)
        mean, std = float(mean_text.strip()), float(std_text.strip())
    except (TypeError, ValueError) as error:
        raise ReportBuildError(f"Invalid mean ± standard deviation in metrics_summary.csv: {field}") from error
    return mean, std


def _load_sample(feature_names: list[str]) -> pd.Series:
    path = _required_file(REPORTS / "sample_row.csv")
    frame = pd.read_csv(path)
    if len(frame) != 1:
        raise ReportBuildError("reports/sample_row.csv must contain exactly one committed sample row.")
    missing = set(feature_names) - set(frame.columns)
    if missing:
        raise ReportBuildError(
            f"reports/sample_row.csv is missing model feature columns: {', '.join(sorted(missing))}"
        )
    row = frame.iloc[0]
    if row[feature_names].isna().any():
        raise ReportBuildError("reports/sample_row.csv has an empty model feature value.")
    return row


def _source_url() -> str:
    path = _required_file(ROOT / "data" / "README.md")
    source = path.read_text(encoding="utf-8")
    match = re.search(r"\[2022 New Jersey HMDA dataset\]\((https://[^)]+)\)", source)
    if not match:
        raise ReportBuildError("Could not find the dataset source link in data/README.md.")
    return match.group(1)


def _notebook_evaluation_images() -> tuple[bytes, bytes]:
    path = _required_file(ROOT / "notebooks" / "01_modeling.ipynb")
    try:
        notebook = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ReportBuildError(f"Invalid notebook JSON in notebooks/01_modeling.ipynb: {error}") from error

    for cell in notebook.get("cells", []):
        source = "".join(cell.get("source", []))
        if "ConfusionMatrixDisplay.from_predictions" not in source or "calibration_curve(y_test" not in source:
            continue
        images = []
        for output in cell.get("outputs", []):
            encoded = output.get("data", {}).get("image/png")
            if encoded:
                if isinstance(encoded, list):
                    encoded = "".join(encoded)
                try:
                    images.append(base64.b64decode(encoded, validate=True))
                except (ValueError, TypeError) as error:
                    raise ReportBuildError("Notebook evaluation figures contain invalid PNG data.") from error
        if len(images) < 2:
            break
        return images[0], images[1]
    raise ReportBuildError(
        "Could not find the committed test confusion matrix and calibration curve "
        "in notebooks/01_modeling.ipynb outputs."
    )


def _load_screenshots(captions: dict[str, str]) -> list[Path]:
    paths = _screenshot_paths()
    for path in paths:
        _required_file(path)
        if path.stem not in captions:
            raise ReportBuildError(f"Missing screenshot caption key: captions.{path.stem}")
    return paths


def _package_versions() -> list[tuple[str, str]]:
    path = _required_file(ROOT / "requirements.txt")
    requirements: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", maxsplit=1)[0].strip()
        if not line:
            continue
        try:
            requirement = Requirement(line)
        except Exception as error:
            raise ReportBuildError(f"Could not parse a requirements.txt line: {line}") from error
        normalized = re.sub(r"[-_.]+", "-", requirement.name).lower()
        requirements[normalized] = str(requirement.specifier).removeprefix("==")

    rows = []
    for display_name, package in TECHNOLOGY_PACKAGES:
        key = re.sub(r"[-_.]+", "-", package).lower()
        if key not in requirements:
            raise ReportBuildError(f"Technology '{display_name}' is missing from requirements.txt.")
        rows.append((display_name, requirements[key]))
    return rows


def _load_fairness_summary() -> list[list[str]]:
    path = _required_file(REPORTS / "fairness.csv")
    frame = pd.read_csv(path)
    fields = {"attribute", "group", "count", "actual_denial_rate", "recall", "false_positive_rate", "small_group"}
    missing = fields - set(frame.columns)
    if missing:
        raise ReportBuildError(f"reports/fairness.csv is missing columns: {', '.join(sorted(missing))}")
    for column in ("actual_denial_rate", "recall", "false_positive_rate"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        if frame[column].isna().any():
            raise ReportBuildError(f"reports/fairness.csv has invalid values in {column}.")
    small = frame["small_group"].map({True: True, False: False, "True": True, "False": False, 1: True, 0: False})
    if small.isna().any():
        raise ReportBuildError("reports/fairness.csv contains invalid small_group values.")
    frame["small_group"] = small.astype(bool)

    rows = [["Sensitive field", "Groups", "Small groups", "Denial-rate range", "Recall range", "False-positive range"]]
    for attribute, group in frame.groupby("attribute", sort=True):
        rows.append(
            [
                str(attribute),
                f"{len(group):,}",
                f"{int(group['small_group'].sum()):,}",
                f"{group['actual_denial_rate'].min():.1%} - {group['actual_denial_rate'].max():.1%}",
                f"{group['recall'].min():.1%} - {group['recall'].max():.1%}",
                f"{group['false_positive_rate'].min():.1%} - {group['false_positive_rate'].max():.1%}",
            ]
        )
    if len(rows) == 1:
        raise ReportBuildError("reports/fairness.csv has no fairness groups.")
    return rows


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "ReportTitle", parent=base["Title"], fontName="Times-Bold", fontSize=21,
            leading=25, alignment=TA_CENTER, textColor=colors.HexColor("#17324D"),
            spaceAfter=8,
        ),
        "domain": ParagraphStyle(
            "Domain", fontName="Times-Italic", fontSize=11, leading=15,
            alignment=TA_CENTER, textColor=colors.HexColor("#4B5563"), spaceAfter=10,
        ),
        "cover_label": ParagraphStyle(
            "CoverLabel", fontName="Times-Bold", fontSize=10, leading=13,
            alignment=TA_CENTER, textColor=colors.HexColor("#17324D"), spaceAfter=7,
        ),
        "cover_note": ParagraphStyle(
            "CoverNote", fontName="Times-Italic", fontSize=10.5, leading=15,
            alignment=TA_CENTER, textColor=colors.HexColor("#4B5563"),
        ),
        "body": ParagraphStyle(
            "Body", fontName="Times-Roman", fontSize=10.3, leading=14,
            alignment=TA_JUSTIFY, spaceAfter=21,
        ),
        "heading": ParagraphStyle(
            "Section", fontName="Times-Bold", fontSize=13.2, leading=16,
            alignment=TA_LEFT, textColor=colors.HexColor("#17324D"),
            spaceBefore=27, spaceAfter=5, keepWithNext=True,
        ),
        "caption": ParagraphStyle(
            "Caption", fontName="Times-Italic", fontSize=8.7, leading=11,
            alignment=TA_LEFT, textColor=colors.HexColor("#333333"), spaceBefore=3,
            spaceAfter=21,
        ),
        "table": ParagraphStyle(
            "TableCell", fontName="Times-Roman", fontSize=8.2, leading=10,
            alignment=TA_LEFT,
        ),
        "table_head": ParagraphStyle(
            "TableHead", fontName="Times-Bold", fontSize=8.2, leading=10,
            alignment=TA_LEFT,
        ),
        "small": ParagraphStyle(
            "Small", fontName="Times-Roman", fontSize=8.7, leading=11,
            alignment=TA_JUSTIFY, spaceAfter=18,
        ),
    }


def _paragraph(text: str, style: ParagraphStyle) -> Paragraph:
    escaped = saxutils.escape(text.strip()).replace("\n", "<br />")
    return Paragraph(escaped, style)


def _table(
    rows: list[list[Any]],
    widths: list[float],
    styles: dict[str, ParagraphStyle],
) -> Table:
    cells = []
    for row_index, row in enumerate(rows):
        para_style = styles["table_head"] if row_index == 0 else styles["table"]
        cells.append([_paragraph(str(value), para_style) for value in row])
    table = Table(cells, colWidths=widths, repeatRows=1, hAlign="LEFT")
    commands: list[tuple[Any, ...]] = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.HexColor("#17324D")),
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor("#17324D")),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    for row_index in range(1, len(rows)):
        commands.append(("LINEBELOW", (0, row_index), (-1, row_index), 0.25, colors.HexColor("#A8B0B8")))
    table.setStyle(TableStyle(commands))
    return table


def _format_sample(value: Any) -> str:
    if pd.isna(value):
        raise ReportBuildError("reports/sample_row.csv contains an empty value for a model feature.")
    if isinstance(value, (int,)):
        return str(value)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number.is_integer():
        return f"{int(number):,}"
    return f"{number:.6g}"


def _comparison_chart(summary: pd.DataFrame, selected_model: str) -> bytes:
    models = summary.loc[~summary["model"].astype(str).str.startswith("Final:")].copy()
    if models.empty:
        raise ReportBuildError("reports/metrics_summary.csv has no model comparison rows.")

    stats = {metric: [_parse_mean_std(value, f"{metric}") for value in models[metric]] for metric in ("pr_auc", "roc_auc")}
    labels = models["model"].astype(str).tolist()
    positions = list(range(len(labels)))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    fig.subplots_adjust(wspace=0.08, left=0.19, right=0.98, top=0.82, bottom=0.20)
    palette = ["#D59A32" if label == selected_model else "#4B7597" for label in labels]
    for axis, metric, title in zip(axes, ("pr_auc", "roc_auc"), ("PR AUC", "ROC AUC")):
        means = [item[0] for item in stats[metric]]
        deviations = [item[1] for item in stats[metric]]
        axis.barh(positions, means, xerr=deviations, color=palette, height=0.62, capsize=2)
        axis.set_title(title, fontsize=9, fontfamily="serif")
        axis.set_xlim(0, 1)
        axis.set_xlabel("Mean across runs", fontsize=8, fontfamily="serif")
        axis.grid(axis="x", color="#D8DDE2", linewidth=0.5)
        axis.set_axisbelow(True)
        axis.tick_params(axis="x", labelsize=7)
    axes[0].set_yticks(positions, labels, fontsize=7, fontfamily="serif")
    axes[0].invert_yaxis()
    for axis in axes:
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
        axis.spines["left"].set_color("#A8B0B8")
        axis.spines["bottom"].set_color("#A8B0B8")
    output = io.BytesIO()
    fig.savefig(output, format="png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output.getvalue()


def _image_flowable(image_bytes: bytes, max_width: float, max_height: float) -> Image:
    image = Image(io.BytesIO(image_bytes))
    image._restrictSize(max_width, max_height)
    image.hAlign = "CENTER"
    return image


def _page_number(canvas: Canvas, document: SimpleDocTemplate, separate_cover: bool, state: dict[str, int]) -> None:
    state["pages"] = document.page
    if separate_cover and document.page == 1:
        return
    page_number = document.page - 1 if separate_cover else document.page
    canvas.saveState()
    canvas.setFont("Times-Roman", 8)
    canvas.setFillColor(colors.HexColor("#4B5563"))
    canvas.drawCentredString(A4[0] / 2, 12 * mm, str(page_number))
    canvas.restoreState()


def _build_story(
    *,
    cover: dict[str, str],
    repository_url: str,
    text: dict[str, str],
    captions: dict[str, str],
    local: LocalConfig,
    metadata: dict[str, Any],
    technology_rows: list[tuple[str, str]],
    sample: pd.Series,
    summary: pd.DataFrame,
    seeds: list[int],
    selected_model: str,
    source_url: str,
    screenshots: list[Path],
    confusion_image: bytes,
    calibration_image: bytes,
    fairness_rows: list[list[str]],
    content_width: float,
) -> list[Any]:
    styles = _styles()
    story: list[Any] = []

    story.append(_paragraph(cover["project_title"], styles["title"]))
    story.append(_paragraph(cover["domain"], styles["domain"]))
    if local.author_names:
        story.append(_paragraph(", ".join(local.author_names), styles["small"]))
    for line in local.extra_cover_lines:
        story.append(_paragraph(line, styles["small"]))
    if local.date:
        story.append(_paragraph(local.date, styles["small"]))
    story.append(Spacer(1, 30 * mm))
    story.append(Paragraph("PROJECT SNAPSHOT", styles["cover_label"]))
    story.append(
        _table(
            [
                ["Project detail", "Recorded value"],
                ["Dataset", str(metadata["data"])],
                ["Modeling records", f"{int(metadata['rows']):,}"],
                ["Model features", f"{len(metadata['feature_names']):,}"],
                ["Frozen model", str(metadata["frozen_choice"]["model"])],
            ],
            [content_width * 0.42, content_width * 0.58],
            styles,
        )
    )
    story.append(Spacer(1, 9 * mm))
    story.append(
        _paragraph(
            "A historical decision estimate, not repayment risk or a lending decision.",
            styles["cover_note"],
        )
    )
    if local.separate_cover_page:
        story.append(PageBreak())
    else:
        story.append(Spacer(1, 7 * mm))

    section_number = 0

    def heading(title: str) -> None:
        nonlocal section_number
        section_number += 1
        story.append(Paragraph(f"{section_number}. {saxutils.escape(title)}", styles["heading"]))

    table_number = 0
    figure_number = 0

    def table_caption(title: str, table: Table) -> None:
        nonlocal table_number
        table_number += 1
        story.append(
            KeepTogether(
                [Paragraph(f"Table {table_number}. {saxutils.escape(title)}", styles["caption"]), table]
            )
        )

    def figure_caption(title: str, figure: Flowable | None = None) -> None:
        nonlocal figure_number
        figure_number += 1
        caption = Paragraph(f"Figure {figure_number}. {saxutils.escape(title)}", styles["caption"])
        story.append(KeepTogether([figure, caption]) if figure is not None else caption)

    heading("Summary")
    story.append(_paragraph(text["summary"], styles["body"]))

    heading("Technologies")
    story.append(_paragraph(text["technology_explanations"], styles["body"]))
    table_caption(
        "Project packages and pinned requirements",
        _table(
            [["Technology", "Version"]] + [[name, version] for name, version in technology_rows],
            [content_width * 0.63, content_width * 0.37],
            styles,
        ),
    )

    heading("Dataset")
    source_paragraph = _paragraph(text["dataset_source"], styles["body"])
    story.append(source_paragraph)
    story.append(
        Paragraph(
            f'Source: <link href="{saxutils.escape(source_url)}" color="#245B7A">2022 New Jersey HMDA dataset</link>.',
            styles["small"],
        )
    )
    feature_names = metadata["feature_names"]
    record_count = int(metadata["rows"])
    story.append(
        _paragraph(
            f"The committed model metadata records {record_count:,} modeling records and {len(feature_names):,} model features.",
            styles["body"],
        )
    )
    story.append(_paragraph(text["preprocessing"], styles["body"]))
    split_rows = metadata["split_rows"]
    table_caption(
        "Recorded modeling split counts",
        _table(
            [["Partition", "Rows"]]
            + [[name.title(), f"{int(split_rows[name]):,}"] for name in ("train", "validation", "test")],
            [content_width * 0.55, content_width * 0.45],
            styles,
        ),
    )
    table_caption(
        "Model feature values from reports/sample_row.csv",
        _table(
            [["Feature", "Value"]]
            + [[name, _format_sample(sample[name])] for name in feature_names],
            [content_width * 0.62, content_width * 0.38],
            styles,
        ),
    )

    heading("ML Model")
    story.append(
        _paragraph(
            f"The recorded final model is {metadata['frozen_choice']['model']}.",
            styles["body"],
        )
    )
    story.append(_paragraph(text["model_algorithm"], styles["body"]))
    story.append(_paragraph(text["training_process"], styles["body"]))

    heading("System Architecture")
    figure_caption(
        "Input, preprocessing, model, API output, and user interface flow",
        ArchitectureDiagram(content_width),
    )
    story.append(_paragraph(text["architecture"], styles["body"]))

    heading("Screenshots")
    for marker, image_path in enumerate(screenshots, start=1):
        screenshot = AnnotatedScreenshot(image_path, marker, content_width, 3.3 * 72)
        label = f"{image_path.name} - {captions[image_path.stem]}"
        story.append(
            KeepTogether(
                [screenshot, Paragraph(f"Screenshot {marker}. {saxutils.escape(label)}", styles["caption"])]
            )
        )

    heading("Results")
    story.append(_paragraph(text["results_notes"], styles["body"]))
    summary_models = summary.loc[~summary["model"].astype(str).str.startswith("Final:")]
    metric_headers = ["Model", "Accuracy", "Precision", "Recall", "F1", "PR AUC", "ROC AUC"]
    metric_rows = [metric_headers]
    for _, row in summary_models.iterrows():
        metric_rows.append([str(row["model"])] + [str(row[metric]) for metric in METRICS])
    table_caption(
        f"Five-run performance (mean ± standard deviation; seeds {', '.join(str(seed) for seed in seeds)})",
        _table(
            metric_rows,
            [content_width * fraction for fraction in (0.20, 0.14, 0.14, 0.12, 0.10, 0.15, 0.15)],
            styles,
        ),
    )
    chart = _comparison_chart(summary_models, selected_model)
    figure_caption(
        f"Model comparison by PR AUC and ROC AUC across {len(seeds)} recorded runs; bars show standard deviations",
        _image_flowable(chart, content_width, 2.0 * 72),
    )

    figure_caption(
        "Final model confusion matrix on the test split from the committed notebook output",
        _image_flowable(confusion_image, content_width * 0.76, 2.35 * 72),
    )
    figure_caption(
        "Final model calibration curve on the test split from the committed notebook output",
        _image_flowable(calibration_image, content_width * 0.68, 2.35 * 72),
    )

    table_caption(
        "Fairness group ranges recorded in reports/fairness.csv",
        _table(fairness_rows, [content_width * fraction for fraction in (0.20, 0.09, 0.11, 0.19, 0.19, 0.22)], styles),
    )
    story.append(_paragraph(text["fairness"], styles["body"]))

    heading("Limitations")
    story.append(_paragraph(text["limitations"], styles["body"]))

    heading("Repository")
    story.append(
        Paragraph(
            f'<link href="{saxutils.escape(repository_url)}" color="#245B7A">{saxutils.escape(repository_url)}</link>',
            styles["body"],
        )
    )
    return story


def build_report(
    *,
    text_path: Path = TEXT_PATH,
    output_path: Path = OUTPUT_PATH,
    local_config: bool = True,
) -> tuple[Path, int]:
    """Build a PDF using committed artifacts only; return its path and page count."""
    required_paths = (
        ROOT / "requirements.txt",
        ROOT / "data" / "README.md",
        ROOT / "models" / "metadata.json",
        ROOT / "models" / "model.joblib",
        REPORTS / "metrics.csv",
        REPORTS / "metrics_summary.csv",
        REPORTS / "sample_row.csv",
        REPORTS / "fairness.csv",
        ROOT / "api" / "main.py",
        ROOT / "frontend" / "app.py",
        ROOT / "src" / "features.py",
        ROOT / "notebooks" / "01_modeling.ipynb",
    )
    for path in required_paths:
        _required_file(path)

    report_cover, text, captions = _validate_report_text(text_path)
    config_path = LOCAL_CONFIG_PATH if local_config and LOCAL_CONFIG_PATH.exists() else None
    local = _load_local_config(config_path)
    metadata = _read_json(ROOT / "models" / "metadata.json")

    required_metadata = {"data", "rows", "feature_names", "split_rows", "frozen_choice"}
    missing = required_metadata - set(metadata)
    if missing:
        raise ReportBuildError(f"models/metadata.json is missing keys: {', '.join(sorted(missing))}")
    if not isinstance(metadata["feature_names"], list) or not metadata["feature_names"]:
        raise ReportBuildError("models/metadata.json key 'feature_names' must be a non-empty list.")
    if not isinstance(metadata["split_rows"], dict) or any(name not in metadata["split_rows"] for name in ("train", "validation", "test")):
        raise ReportBuildError("models/metadata.json key 'split_rows' must contain train, validation, and test.")
    if sum(int(metadata["split_rows"][name]) for name in ("train", "validation", "test")) != int(metadata["rows"]):
        raise ReportBuildError("Split counts in models/metadata.json do not sum to its recorded row count.")
    if not isinstance(metadata["frozen_choice"], dict) or not metadata["frozen_choice"].get("model"):
        raise ReportBuildError("models/metadata.json key 'frozen_choice.model' is missing.")

    selected_model = str(metadata["frozen_choice"]["model"])
    summary, seeds = _load_metrics(selected_model)
    sample = _load_sample(metadata["feature_names"])
    technology_rows = _package_versions()
    screenshots = _load_screenshots(captions)
    confusion_image, calibration_image = _notebook_evaluation_images()
    fairness_rows = _load_fairness_summary()
    source_url = _source_url()

    page_width, _ = A4
    margin_x = 19 * mm
    margin_top = 18 * mm
    margin_bottom = 20 * mm
    content_width = page_width - 2 * margin_x
    story = _build_story(
        cover=report_cover["cover"],
        repository_url=report_cover["repository_url"],
        text=text,
        captions=captions,
        local=local,
        metadata=metadata,
        technology_rows=technology_rows,
        sample=sample,
        summary=summary,
        seeds=seeds,
        selected_model=selected_model,
        source_url=source_url,
        screenshots=screenshots,
        confusion_image=confusion_image,
        calibration_image=calibration_image,
        fairness_rows=fairness_rows,
        content_width=content_width,
    )

    buffer = io.BytesIO()
    page_state = {"pages": 0}
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=margin_x,
        rightMargin=margin_x,
        topMargin=margin_top,
        bottomMargin=margin_bottom,
        title=report_cover["cover"]["project_title"],
        author=", ".join(local.author_names) if local.author_names else "",
    )
    footer = lambda canvas, doc: _page_number(canvas, doc, local.separate_cover_page, page_state)
    document.build(story, onFirstPage=footer, onLaterPages=footer)
    page_count = page_state["pages"]
    if local.max_pages is not None and page_count > local.max_pages:
        raise ReportBuildError(
            f"Generated PDF has {page_count} pages, exceeding local max_pages={local.max_pages}."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(buffer.getvalue())
    return output_path, page_count


def main() -> int:
    try:
        path, pages = build_report()
    except (ReportBuildError, OSError, KeyError, TypeError, ValueError) as error:
        print(f"Report generation stopped: {error}", file=sys.stderr)
        return 1
    try:
        shown_path = path.relative_to(ROOT).as_posix()
    except ValueError:
        shown_path = str(path)
    print(f"Created {shown_path} ({pages} pages).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
