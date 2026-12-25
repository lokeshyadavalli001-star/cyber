"""Generate a formatted, shareable PDF guide documenting all project references and implementations."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from fpdf import FPDF

DOCS_DIR = Path(__file__).resolve().parent
PDF_PATH = DOCS_DIR / "APT_Detection_XAI_References_Guide.pdf"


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


class ReferencesPDF(FPDF):
    def header(self) -> None:
        if self.page_no() == 1:
            return
        self.set_font("Helvetica", "B", 8.5)
        self.set_text_color(30, 58, 138)
        self.cell(
            self.epw,
            6,
            "Explainable AI for APT Detection - References Usage & Implementation Guide",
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

    def section_heading(self, title: str) -> None:
        self.ln(3)
        self.set_font("Helvetica", "B", 12.5)
        self.set_text_color(15, 23, 42)
        self.multi_cell(self.epw, 7, _ascii(title), new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(56, 189, 248)
        self.line(self.l_margin, self.get_y(), self.l_margin + 45, self.get_y())
        self.ln(2.5)

    def ref_card(
        self,
        number: int,
        title: str,
        citation: str,
        role: str,
        implementation: str,
        safeguard: str,
    ) -> None:
        if self.get_y() > 235:
            self.add_page()

        self.ln(2)
        # Header bar
        self.set_fill_color(241, 245, 249)
        self.set_draw_color(148, 163, 184)
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(15, 23, 42)
        self.multi_cell(
            self.epw,
            7.5,
            _ascii(f"  {number}. {title}"),
            border=1,
            fill=True,
            new_x="LMARGIN",
            new_y="NEXT",
        )

        # Citation box
        self.set_font("Helvetica", "I", 9)
        self.set_text_color(51, 65, 85)
        self.multi_cell(
            self.epw,
            5.2,
            _ascii(f"Citation: {citation}"),
            new_x="LMARGIN",
            new_y="NEXT",
        )
        self.ln(1)

        for label, body in (
            ("Role in Research System:", role),
            ("Codebase Implementation:", implementation),
            ("Scientific Safeguard / Note:", safeguard),
        ):
            self.set_font("Helvetica", "B", 9.3)
            self.set_text_color(30, 58, 138)
            self.cell(self.epw, 5.2, _ascii(label), new_x="LMARGIN", new_y="NEXT")
            self.set_font("Helvetica", "", 9.3)
            self.set_text_color(30, 41, 59)
            self.multi_cell(self.epw, 5.0, _ascii(body), new_x="LMARGIN", new_y="NEXT")
            self.ln(0.8)


def build_references_pdf() -> Path:
    pdf = ReferencesPDF()
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_page()

    # Title banner
    pdf.set_fill_color(15, 23, 42)
    pdf.rect(pdf.l_margin, pdf.get_y(), pdf.epw, 30, style="F")
    pdf.set_xy(pdf.l_margin + 5, pdf.get_y() + 5)
    pdf.set_font("Helvetica", "B", 15)
    pdf.set_text_color(248, 250, 252)
    pdf.multi_cell(
        pdf.epw - 10,
        7.5,
        "References Usage & Implementation Guide",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.set_x(pdf.l_margin + 5)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(148, 163, 184)
    pdf.multi_cell(
        pdf.epw - 10,
        5.5,
        "Explainable Artificial Intelligence for Advanced Persistent Threat Detection (Random Forest, ML/DL Zoo & SHAP)",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.set_y(pdf.get_y() + 7)

    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(30, 41, 59)
    pdf.multi_cell(
        pdf.epw,
        5.3,
        _ascii(
            "This document explains how each academic paper and cybersecurity dataset reference cited in the project "
            "(Page 7: Research & About and README.md) is directly implemented across preprocessing, training, "
            "explainability, dataset adaptation, and scientific evaluation modules."
        ),
        new_x="LMARGIN",
        new_y="NEXT",
    )

    pdf.section_heading("Quick Mapping Overview")
    rows = [
        ("1. Breiman (2001)", "Random Forest bagging classifier", "src/config.py, src/train.py, src/model_zoo.py, src/predict.py"),
        ("2. Lundberg & Lee (2017)", "Unified SHAP additive attributions", "src/explainability.py, src/xai_benchmark.py, src/risk_scoring.py"),
        ("3. Lundberg et al. (2020)", "Exact TreeExplainer & global tree SHAP", "src/explainability.py, src/train.py, src/xai_benchmark.py"),
        ("4. Chawla et al. (2002)", "SMOTE train-fold imbalance resampling", "src/preprocessing.py"),
        ("5. DARPA OpTC", "Preferred primary host eCAR schema adapter", "src/datasets.py (OpTCAdapter), src/apt_analysis.py"),
        ("6. Kent (2015) LANL", "Multi-source auth & flow dataset adapter", "src/datasets.py (LANLAdapter)"),
        ("7. Sharafaldin et al. (2018)", "CSE-CIC-IDS2018 flow adapter & ratios", "src/datasets.py (CICIDS2018Adapter), src/feature_engineering.py"),
    ]
    col_w = [44, 62, pdf.epw - 106]
    pdf.set_font("Helvetica", "B", 8.8)
    pdf.set_fill_color(226, 232, 240)
    pdf.set_text_color(15, 23, 42)
    for h, w in zip(("Reference", "Implemented Role", "Primary Files"), col_w):
        pdf.cell(w, 6.5, h, border=1, fill=True)
    pdf.ln()

    pdf.set_font("Helvetica", "", 8.3)
    pdf.set_text_color(30, 41, 59)
    for ref_col, role_col, file_col in rows:
        pdf.cell(col_w[0], 6.0, _ascii(ref_col), border=1)
        pdf.cell(col_w[1], 6.0, _ascii(role_col), border=1)
        pdf.cell(col_w[2], 6.0, _ascii(file_col), border=1)
        pdf.ln()

    pdf.section_heading("Detailed Reference Implementations")

    cards = [
        (
            "Random Forests",
            "Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5-32.",
            "Primary bagging decision-tree ensemble used for 3-class threat classification (Benign, Suspicious, Malicious) alongside 25 additional ML and DL models.",
            "Configured via RandomForestConfig in src/config.py (n_estimators, max_depth, min_samples_split, min_samples_leaf, class_weight, random_state), trained in src/train.py using sklearn.ensemble.RandomForestClassifier, evaluated in evaluate_all_models_on_split alongside src/model_zoo.py, and served via ThreatDetectionPipeline in src/predict.py.",
            "Random Forest predict_proba outputs represent uncalibrated tree-vote proportions rather than calibrated posterior probabilities; this note is enforced in app/views/overview.py and generated PDF reports.",
        ),
        (
            "Unified SHAP Attribution Framework",
            "Lundberg, S. M., & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. Advances in Neural Information Processing Systems (NeurIPS), 30.",
            "Provides the additive game-theoretic Shapley framework (expected_value baseline plus per-feature signed contributions) for auditing individual and global threat classifications.",
            "Implemented in SHAPExplainerService (src/explainability.py) via compute_shap_3d, generating local waterfall and force plots, top contributing feature tables, and feature-grounded natural-language explanations (_build_human_explanation). Signed SHAP magnitudes also inform RiskScoringEngine (src/risk_scoring.py) and are cross-checked against LimeTabularExplainer in src/xai_benchmark.py.",
            "SHAP attributions reflect statistical model association learned from observed features relative to the baseline; the system explicitly distinguishes model attribution from causal proof.",
        ),
        (
            "Exact TreeExplainer & Global Tree Understanding",
            "Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., et al. (2020). From local explanations to global understanding with explainable AI for trees. Nature Machine Intelligence, 2(1), 56-67.",
            "Enables exact polynomial-time SHAP attributions on tree ensembles (shap.TreeExplainer) and aggregates local attributions into global rankings and beeswarm summaries.",
            "Used in SHAPExplainerService.explain_global (src/explainability.py) to compute mean |SHAP| feature importance rankings, per-class importance breakdowns, and global beeswarm plots shown in app/views/explainability.py. Also powers fast TreeSHAP inside evaluate_all_models_on_split (src/train.py) and the 40% ANOVA + 60% Global SHAP feature selection stage in src/xai_benchmark.py.",
            "Multiclass SHAP shapes are strictly normalized to (n_samples, n_features, n_classes) before indexing to prevent class-axis misalignment.",
        ),
        (
            "SMOTE Minority Oversampling",
            "Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic Minority Over-sampling Technique. Journal of Artificial Intelligence Research, 16, 321-357.",
            "Balances skewed cybersecurity class distributions where Suspicious and Malicious APT events are heavily outnumbered by Benign baseline traffic.",
            "Implemented via imblearn.over_sampling.SMOTE inside CybersecurityPreprocessor.apply_resampling (src/preprocessing.py), automatically adapting k_neighbors = min(5, min_count - 1) for smaller minority sets.",
            "Data partitioning always runs first via leakage-safe group splitting (campaign_id, host_id, user_id, src_ip) or chronological timestamp splitting; SMOTE is applied strictly to training folds so synthetic samples never leak into test evaluation.",
        ),
        (
            "DARPA Transparent Computing / OpTC Dataset",
            "DARPA Transparent Computing / Operationally Transparent Cyber (OpTC) Dataset. FiveDirections / DARPA. https://github.com/FiveDirections/OpTC-data",
            "Preferred primary dataset (preferred_rank=1) providing enterprise host eCAR provenance telemetry and red-team APT activity schemas.",
            "Configured in SUPPORTED_DATASETS['optc'] with acquisition guidance and normalized by OpTCAdapter (src/datasets.py). Maps actorID -> user_id, hostname -> host_id, properties.src_ip/dest_ip/dest_port/size/protocol, action -> optc_action, and object -> optc_object while preserving original_label. Process/privilege/registry concepts also guide the 7 defensive stages in src/apt_analysis.py.",
            "External OpTC files are never bundled automatically; when absent in data/raw/optc/, runs fall back to the clearly flagged synthetic_demo dataset (is_synthetic=True).",
        ),
        (
            "LANL Cyber Security Dataset",
            "Kent, A. D. (2015). Comprehensive, Multi-Source Cyber-Security Events. Los Alamos National Laboratory. https://csr.lanl.gov/data/cyber1/",
            "Secondary enterprise security dataset (preferred_rank=2) covering multi-source authentication, process, flow, and redteam compromise logs.",
            "Registered in SUPPORTED_DATASETS['lanl'] and implemented by LANLAdapter (src/datasets.py), normalizing src_computer/source_computer -> host_id, src_user/source_user -> user_id, duration -> connection_duration_sec, byte_count -> bytes_sent, and time -> timestamp alongside redteam labels.",
            "Group-based splitting prevents host or user identity memorization during training and evaluation.",
        ),
        (
            "CSE-CIC-IDS2018 Network Intrusion Dataset",
            "Sharafaldin, I., Lashkari, A. H., & Ghorbani, A. A. (2018). Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization (CSE-CIC-IDS2018). ICISSP. https://www.unb.ca/cic/datasets/ids-2018.html",
            "Network-flow benchmark dataset (preferred_rank=3) supporting CICFlowMeter statistical traffic tables across benign and intrusion categories.",
            "Registered in SUPPORTED_DATASETS['cicids2018'] and handled by CICIDS2018Adapter (src/datasets.py). Maps Flow Duration (microseconds -> seconds) to connection_duration_sec, TotLen Fwd/Bwd Pkts to bytes_sent/bytes_received, Tot Fwd/Bwd Pkts sum to packet_count, Flow Pkts/s to connection_frequency_per_min, and Dst Port to dst_port, with derived ratios computed in src/feature_engineering.py only when source columns exist.",
            "Derived features are never fabricated for missing telemetry, and cross-dataset labels are never treated as directly equivalent.",
        ),
    ]

    for idx, (title, citation, role, impl, safe) in enumerate(cards, start=1):
        pdf.ref_card(idx, title, citation, role, impl, safe)

    PDF_PATH.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(PDF_PATH))
    return PDF_PATH


if __name__ == "__main__":
    out = build_references_pdf()
    print(f"Generated: {out}")
