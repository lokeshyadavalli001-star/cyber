"""Generate a formatted academic PDF from the technical documentation and live model metadata."""

from __future__ import annotations

import base64
import io
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from fpdf import FPDF

DOCS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DOCS_DIR.parent
MD_PATH = DOCS_DIR / "DOCUMENTATION.md"
PDF_PATH = DOCS_DIR / "APT_Detection_XAI_Documentation.pdf"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"


def _ascii(text: str) -> str:
    replacements = {
        "\u2014": "--",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2265": ">=",
        "\u2264": "<=",
        "\u00b1": "+/-",
        "\u00d7": "x",
        "\u2192": "->",
        "\u2022": "-",
        "\u03c6": "phi",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    return text.encode("latin-1", errors="replace").decode("latin-1")


class AcademicDocsPDF(FPDF):
    def header(self) -> None:
        if self.page_no() == 1:
            return
        self.set_font("Helvetica", "B", 8.5)
        self.set_text_color(30, 58, 138)
        self.cell(
            self.epw,
            6,
            "Explainable AI for APT Detection Using Random Forest and SHAP - Technical Documentation",
            align="L",
            new_x="LMARGIN",
            new_y="NEXT",
        )
        self.set_draw_color(203, 213, 225)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(3)

    def footer(self) -> None:
        self.set_y(-13)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 116, 139)
        self.cell(
            self.epw,
            8,
            f"Page {self.page_no()} | Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
            align="C",
        )


def _strip_md_inline(line: str) -> str:
    line = re.sub(r"\*\*(.*?)\*\*", r"\1", line)
    line = re.sub(r"\*(.*?)\*", r"\1", line)
    line = re.sub(r"`([^`]+)`", r"\1", line)
    line = line.replace("$$", "")
    line = line.replace("\\text{RiskScore}", "RiskScore")
    line = line.replace("\\text{Malicious}", "Malicious")
    line = line.replace("\\text{Suspicious}", "Suspicious")
    line = line.replace("\\text{score}", "score")
    line = line.replace("\\cdot", "*")
    line = line.replace("\\times", "x")
    line = line.replace("\\min", "min")
    line = line.replace("\\ge", ">=")
    line = line.replace("\\le", "<=")
    line = line.replace("\\frac", "")
    line = line.replace("$", "")
    return line.strip()


def build_pdf() -> Path:
    md_text = MD_PATH.read_text(encoding="utf-8")
    lines = md_text.splitlines()

    pdf = AcademicDocsPDF()
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_page()

    # Cover header block
    pdf.set_fill_color(15, 23, 42)
    pdf.set_text_color(248, 250, 252)
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(
        pdf.epw,
        9,
        _ascii("Explainable Artificial Intelligence for Advanced Persistent Threat Detection Using Random Forest and SHAP"),
        fill=True,
        padding=4,
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.set_fill_color(30, 58, 138)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_x(pdf.l_margin)
    pdf.cell(
        pdf.epw,
        7,
        "  Complete Technical & Postgraduate Research Documentation",
        fill=True,
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.ln(5)

    in_code_block = False
    code_lang = ""
    code_buffer: list[str] = []
    table_rows: list[list[str]] = []

    def _flush_table() -> None:
        nonlocal table_rows
        if not table_rows:
            return
        # Filter out markdown separator row like | :--- | :--- |
        cleaned_rows = [
            r for r in table_rows if not all(re.fullmatch(r":?-{2,}:?", c.strip()) for c in r)
        ]
        table_rows = []
        if not cleaned_rows:
            return
        pdf.ln(1.5)
        pdf.set_font("Helvetica", "", 8.2)
        pdf.set_text_color(30, 41, 59)
        with pdf.table(
            borders_layout="HORIZONTAL_LINES",
            cell_fill_color=(248, 250, 252),
            cell_fill_mode="ROWS",
            line_height=5.2,
            text_align="LEFT",
        ) as table:
            for r_idx, row in enumerate(cleaned_rows):
                t_row = table.row()
                if r_idx == 0:
                    pdf.set_font("Helvetica", "B", 8.4)
                else:
                    pdf.set_font("Helvetica", "", 8.0)
                for cell in row:
                    t_row.cell(_ascii(_strip_md_inline(cell)))
        pdf.ln(2.5)

    def _flush_code() -> None:
        nonlocal code_buffer, code_lang
        if not code_buffer:
            return
        if code_lang == "mermaid":
            pdf.set_x(pdf.l_margin)
            pdf.set_font("Helvetica", "I", 8.5)
            pdf.set_text_color(71, 85, 105)
            pdf.multi_cell(
                pdf.epw,
                5,
                "[System Architecture Flow: Streamlit Dashboard (7 Pages) -> BackendClient -> FastAPI REST API -> SQLite DB & Core ML/XAI Pipeline (Datasets -> Feature Engineering -> Preprocessor -> Random Forest -> SHAP TreeExplainer + APT Correlation + Risk Scoring -> CSV/PDF Reports)]",
                new_x="LMARGIN",
                new_y="NEXT",
            )
            pdf.ln(2)
        else:
            pdf.set_x(pdf.l_margin)
            pdf.set_fill_color(241, 245, 249)
            pdf.set_text_color(15, 23, 42)
            pdf.set_font("Courier", "", 8.5)
            block_txt = "\n".join(_ascii(c) for c in code_buffer)
            pdf.multi_cell(pdf.epw, 4.8, block_txt, fill=True, padding=2.5, new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2)
        code_buffer = []
        code_lang = ""

    for raw_line in lines[3:]:  # Skip top title already rendered in cover banner
        stripped = raw_line.strip()

        if stripped.startswith("```"):
            _flush_table()
            if not in_code_block:
                in_code_block = True
                code_lang = stripped[3:].strip().lower()
                code_buffer = []
            else:
                in_code_block = False
                _flush_code()
            continue

        if in_code_block:
            code_buffer.append(raw_line)
            continue

        if stripped.startswith("|") and stripped.endswith("|"):
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            table_rows.append(cells)
            continue
        else:
            _flush_table()

        if not stripped or stripped == "---":
            pdf.ln(2)
            continue

        if stripped.startswith("## "):
            heading = _strip_md_inline(stripped[3:])
            pdf.ln(2)
            pdf.set_x(pdf.l_margin)
            pdf.set_fill_color(241, 245, 249)
            pdf.set_text_color(15, 23, 42)
            pdf.set_font("Helvetica", "B", 11.5)
            pdf.cell(pdf.epw, 7.5, _ascii(heading), fill=True, new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1.5)
            continue

        if stripped.startswith("### "):
            sub = _strip_md_inline(stripped[4:])
            pdf.ln(1)
            pdf.set_x(pdf.l_margin)
            pdf.set_text_color(30, 58, 138)
            pdf.set_font("Helvetica", "B", 10)
            pdf.multi_cell(pdf.epw, 5.5, _ascii(sub), new_x="LMARGIN", new_y="NEXT")
            pdf.ln(0.5)
            continue

        if stripped.startswith("> "):
            note = _strip_md_inline(stripped[2:])
            pdf.set_x(pdf.l_margin)
            pdf.set_fill_color(254, 243, 199)
            pdf.set_text_color(120, 53, 15)
            pdf.set_font("Helvetica", "I", 8.8)
            pdf.multi_cell(pdf.epw, 5.0, _ascii(note), fill=True, padding=2.5, new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2)
            continue

        # Regular paragraph / bullet / numbered item
        pdf.set_x(pdf.l_margin)
        pdf.set_text_color(30, 41, 59)
        pdf.set_font("Helvetica", "", 9.2)
        text = _strip_md_inline(stripped)
        if text.startswith("- "):
            text = "  - " + text[2:]
        pdf.multi_cell(pdf.epw, 5.0, _ascii(text), new_x="LMARGIN", new_y="NEXT")

    _flush_table()

    # Append live SHAP charts if available in models/model_metadata.json
    if METADATA_PATH.exists():
        meta = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        plots = meta.get("global_shap_plots", {})
        if plots.get("global_importance_b64") or plots.get("summary_beeswarm_b64"):
            pdf.add_page()
            pdf.set_x(pdf.l_margin)
            pdf.set_fill_color(241, 245, 249)
            pdf.set_text_color(15, 23, 42)
            pdf.set_font("Helvetica", "B", 11.5)
            pdf.cell(
                pdf.epw,
                7.5,
                "Appendix: Observed Global SHAP Attribution Plots (Synthetic Baseline Model)",
                fill=True,
                new_x="LMARGIN",
                new_y="NEXT",
            )
            pdf.ln(3)
            for key, caption in (
                ("global_importance_b64", "Figure A1: Global SHAP Feature Importance (Mean |SHAP|)"),
                ("summary_beeswarm_b64", "Figure A2: SHAP Beeswarm Summary Plot (Malicious Class)"),
            ):
                b64 = plots.get(key)
                if b64:
                    img_bytes = base64.b64decode(b64)
                    pdf.set_x(pdf.l_margin)
                    pdf.image(io.BytesIO(img_bytes), x=pdf.l_margin + 10, w=165)
                    pdf.set_x(pdf.l_margin)
                    pdf.set_font("Helvetica", "I", 8.5)
                    pdf.set_text_color(71, 85, 105)
                    pdf.cell(pdf.epw, 6, caption, align="C", new_x="LMARGIN", new_y="NEXT")
                    pdf.ln(4)

    pdf.output(str(PDF_PATH))
    return PDF_PATH


if __name__ == "__main__":
    out = build_pdf()
    print(f"Generated PDF: {out} ({out.stat().st_size} bytes)")
