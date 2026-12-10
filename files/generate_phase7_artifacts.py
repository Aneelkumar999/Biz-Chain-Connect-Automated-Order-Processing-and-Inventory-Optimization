"""Generate Phase 7 architecture diagrams (figures/phase7/) and conference_slides.pptx."""
from __future__ import annotations

import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

BASE_DIR = Path(__file__).resolve().parent.parent
FIG7_DIR = BASE_DIR / "figures" / "phase7"
FIG4_DIR = BASE_DIR / "figures" / "phase4"
PPTX_PATH = BASE_DIR / "conference_slides.pptx"


def _draw_box_diagram(title: str, boxes: list[tuple[float, float, float, float, str, str]], arrows: list[tuple[tuple[float, float], tuple[float, float], str]], out_path: Path):
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.5)
    ax.axis("off")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)

    for x, y, w, h, label, color in boxes:
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12", facecolor=color, edgecolor="#2c3e50", linewidth=1.6)
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=9.5, fontweight="bold", color="#1a252f")

    for (x1, y1), (x2, y2), lbl in arrows:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.8, color="#34495e"))
        if lbl:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.14, lbl, ha="center", va="bottom", fontsize=8, color="#34495e")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def generate_diagrams():
    FIG7_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Overall Architecture (Offline vs Live)
    _draw_box_diagram(
        "1. Overall BizChainConnect Architecture (Offline Training vs. Live Inference)",
        [
            (0.4, 3.6, 2.1, 1.1, "Olist Daily Grid\n53 SKUs x 597d\n(data/features)", "#e8f4f8"),
            (3.0, 3.6, 2.2, 1.1, "Offline Phase 1\n27 Causal Features\nXGBoost + Ridge", "#d4efdf"),
            (5.8, 3.6, 2.2, 1.1, "Offline Phase 3\nLeadTimeEnv Replay\n8D DDQN (150 ep)", "#fdebd0"),
            (8.4, 3.6, 1.3, 1.1, "Phase 4.1\n53-SKU Paired\nEval (63d)", "#f5eef8"),
            (0.4, 0.9, 2.1, 1.2, "SQLite DB\ninventory &\npurchase_orders", "#ebdef0"),
            (3.1, 0.9, 2.5, 1.2, "Live 8D Inference\nxgb_model_v2 +\nddqn_leadtime_v1", "#d6eaf8"),
            (6.2, 0.9, 1.8, 1.2, "FastAPI\nREST API\n(:8001)", "#fcf3cf"),
            (8.4, 0.9, 1.3, 1.2, "Streamlit\nDashboard\n(:8501)", "#fadbd8"),
        ],
        [
            ((2.5, 4.15), (3.0, 4.15), "Chrono Split"),
            ((5.2, 4.15), (5.8, 4.15), "Frozen Forecast"),
            ((8.0, 4.15), (8.4, 4.15), "Test"),
            ((4.1, 3.6), (4.1, 2.1), "xgb_model_v2"),
            ((6.9, 3.6), (4.8, 2.1), "ddqn_leadtime_v1"),
            ((2.5, 1.5), (3.1, 1.5), "8D State"),
            ((5.6, 1.5), (6.2, 1.5), "Action"),
            ((8.0, 1.5), (8.4, 1.5), "JSON"),
        ],
        FIG7_DIR / "fig_arch_1_overall.png",
    )

    # 2. Forecasting Pipeline
    _draw_box_diagram(
        "2. Demand Forecasting Pipeline (Leak-Free & Chronologically Purged)",
        [
            (0.3, 2.2, 1.9, 1.2, "Daily Per-SKU\nSales\n(31,641 rows)", "#e8f4f8"),
            (2.6, 2.2, 2.2, 1.2, "Per-SKU shift(1)\n27 Causal Features\n(No Cross-SKU Bleed)", "#d4efdf"),
            (5.2, 2.2, 2.2, 1.2, "7-Day Purged Split\nTrain <= 2018-04-20\nVal / Test >= 06-23", "#fdebd0"),
            (7.8, 2.2, 1.9, 1.2, "Benchmark (n=2,968)\nRidge R2=0.9041\nXGB R2=0.8664", "#d6eaf8"),
        ],
        [
            ((2.2, 2.8), (2.6, 2.8), ""),
            ((4.8, 2.8), (5.2, 2.8), "Target y_t"),
            ((7.4, 2.8), (7.8, 2.8), "Holdout"),
        ],
        FIG7_DIR / "fig_arch_2_forecasting.png",
    )

    # 3. 8D State Construction
    _draw_box_diagram(
        "3. Live 8D Lead-Time-Aware State Construction",
        [
            (0.4, 3.7, 2.3, 1.0, "inventory table\non_hand - reserved", "#ebdef0"),
            (0.4, 2.2, 2.3, 1.0, "purchase_orders\n1-7d, 8-14d, 15+d\n(due <=0d excluded)", "#fcf3cf"),
            (0.4, 0.7, 2.3, 1.0, "Phase 1 Forecast\n& lead_times.csv", "#d4efdf"),
            (3.6, 1.7, 3.0, 2.0, "8D Normalized State\n[I/200, f/50, std/25,\nQ1-7/200, Q8-14/200,\nQ15+/200, L/30, sku]", "#d6eaf8"),
            (7.3, 1.7, 2.3, 2.0, "ddqn_leadtime_v1\nAction in {0..50}\nClamped by\n200 - InvPos", "#fdebd0"),
        ],
        [
            ((2.7, 4.2), (3.6, 3.1), ""),
            ((2.7, 2.7), (3.6, 2.7), ""),
            ((2.7, 1.2), (3.6, 2.3), ""),
            ((6.6, 2.7), (7.3, 2.7), "strict=True"),
        ],
        FIG7_DIR / "fig_arch_3_8d_state.png",
    )

    # 4. PO Lifecycle
    _draw_box_diagram(
        "4. Simulated Purchase-Order Lifecycle (Atomic & Idempotent)",
        [
            (0.4, 2.2, 2.1, 1.2, "POST /purchase-orders\nSKU + qty > 0\nIP + qty <= 200\nIdempotency Check", "#d4efdf"),
            (3.1, 2.2, 2.1, 1.2, "Status: in_transit\nexpected_delivery_at\n= created + L days", "#fcf3cf"),
            (5.9, 3.4, 2.5, 1.1, "POST .../receive\nAtomic BEGIN IMMEDIATE\non_hand += qty (once)", "#d6eaf8"),
            (5.9, 0.9, 2.5, 1.1, "POST .../cancel\nRemoved from\ntransit buckets", "#fadbd8"),
        ],
        [
            ((2.5, 2.8), (3.1, 2.8), "409 if conflict"),
            ((5.2, 3.1), (5.9, 3.9), "Due"),
            ((5.2, 2.5), (5.9, 1.5), "Cancel"),
        ],
        FIG7_DIR / "fig_arch_4_po_lifecycle.png",
    )

    # 5. End-to-End Application Workflow
    _draw_box_diagram(
        "5. End-to-End Live Demonstration Workflow",
        [
            (0.3, 2.2, 1.7, 1.2, "1. Preview\nGET /reorder\n(No DB write)", "#e8f4f8"),
            (2.3, 2.2, 1.8, 1.2, "2. Create PO\nPOST /purchase-\norders", "#d4efdf"),
            (4.4, 2.2, 1.8, 1.2, "3. Updated 8D\nTransit Bucket\nPopulated", "#fcf3cf"),
            (6.5, 2.2, 1.6, 1.2, "4. Advance\nDate & Receive\nPO Once", "#fdebd0"),
            (8.4, 2.2, 1.3, 1.2, "5. Post-Rec\nPreview\nQty Drops", "#d6eaf8"),
        ],
        [
            ((2.0, 2.8), (2.3, 2.8), ""),
            ((4.1, 2.8), (4.4, 2.8), ""),
            ((6.2, 2.8), (6.5, 2.8), ""),
            ((8.1, 2.8), (8.4, 2.8), ""),
        ],
        FIG7_DIR / "fig_arch_5_e2e_workflow.png",
    )


def build_pptx():
    """Create a valid 12-slide 16:9 OOXML conference_slides.pptx with images and notes."""
    slides_spec = [
        (
            "BizChainConnect: Forecasting-Driven, Lead-Time-Aware RL for Inventory Optimization",
            [
                "Author Names To Be Added | Institutional Affiliations To Be Added",
                "Conference Presentation Draft (Planning Assumption: 8–10 Minute Slot)",
                "Branch: conference-fixes-dec-2026 | Reproducible & Audit-Verified",
            ],
            "Open by introducing BizChainConnect: an end-to-end framework combining leak-free daily demand forecasting, lead-time-aware Double DQN, and a persistent simulated purchase-order pipeline.",
            None,
        ),
        (
            "Problem Statement & Research Motivation",
            [
                "Multi-SKU retail demand is zero-inflated (44.29% zero-sale days) and volatile.",
                "Supplier deliveries take 7–19 days (mean 10.19 days in data/lead_times.csv).",
                "Forecasting-only pipelines ignore delayed order arrivals and capacity limits (200u).",
                "Zero-lead-time RL simulators fail to capture pipeline stock already in transit.",
            ],
            "Explain why decoupling forecasting from zero-lead-time RL is insufficient when deliveries take 1–3 weeks.",
            None,
        ),
        (
            "Research Objectives & Verified Contributions",
            [
                "1. Leak-free, chronologically purged 27-feature demand forecasting pipeline.",
                "2. 8D Lead-Time-Aware DDQN with 3 in-transit pipeline buckets (1–7d, 8–14d, 15+d).",
                "3. SKU-clustered paired evaluation across 7 policies (53 SKUs x 3 seeds = 159 ep).",
                "4. Persistent SQLite PO lifecycle integrated with FastAPI & Streamlit.",
            ],
            "Emphasize scientific rigor: honest model comparisons, uncalibrated cost units, and simulated internal POs.",
            FIG7_DIR / "fig_arch_1_overall.png",
        ),
        (
            "Dataset & Leakage-Controlled Forecasting Methodology",
            [
                "53 Olist product-category SKUs x 597 days (2017-01-05 to 2018-08-24; 31,641 rows).",
                "27 causal features computed strictly within each SKU via shift(1).",
                "7-day forward average target y_t = (1/7) sum_{k=1..7} qty(t+k) (units/day).",
                "7-day purged chronological split: Train <= 04-20 | Val 04-28..06-15 | Test 06-23..08-17 (56d, n=2,968).",
            ],
            "Contrast this leak-free chronological setup against earlier exploratory runs (target_7>12 filter, random split).",
            FIG7_DIR / "fig_arch_2_forecasting.png",
        ),
        (
            "Forecasting Results: Ridge vs. XGBoost (56-Day Holdout, n=2,968)",
            [
                "Ridge Regression (alpha=0.1): MAE=1.2175, RMSE=2.1520, R2=0.9041, wMAPE=25.66%.",
                "Random Forest (200 trees): MAE=1.3235, RMSE=2.4621, R2=0.8744, wMAPE=27.90%.",
                "XGBoost (squarederror, log1p): MAE=1.3353, RMSE=2.5391, R2=0.8664, wMAPE=28.15%.",
                "XGBoost (tweedie, p=1.2): MAE=1.3552, RMSE=2.5751, R2=0.8626, wMAPE=28.56%.",
                "Legacy 98.45% / R2=0.9765 numbers are historical only; Ridge outperformed XGBoost here.",
            ],
            "Report honestly that Ridge outperformed XGBoost on point accuracy, while XGBoost is retained as the modular downstream interface.",
            None,
        ),
        (
            "Inventory Optimization Architecture",
            [
                "Discrete Action Space: A = {0, 10, 20, 30, 40, 50} units, capped by 200 - InvPos.",
                "Inventory Position: IP = On-Hand + Outstanding Orders - Reserved.",
                "Uncalibrated Simulation Reward: r_t = 1.0*sales - 0.5*on_hand - 50.0*unmet.",
                "Strict checkpoint loading (strict=True) with explicit fallback reporting.",
            ],
            "Highlight that cost units are uncalibrated simulation weights (1.0 / 0.5 / 50.0), not real currency.",
            FIG7_DIR / "fig_arch_3_8d_state.png",
        ),
        (
            "Original 4D DDQN vs. Lead-Time-Aware 8D DDQN",
            [
                "Phase 2 Original 4D (ddqn_baseline_v2): 0-day lead time, Gaussian demand, 120 ep.",
                "Phase 3 8D (ddqn_leadtime_v1): 8D state with 1-7d, 8-14d, 15+d transit buckets, 150 ep.",
                "Phase 4.1 4D Ablation: Trained in LeadTimeInventoryEnv without transit buckets.",
                "8D cuts holding cost by 80% vs. 4D ablation (359.23 vs. 1,789.35 cost units/mo).",
            ],
            "Distinguish the 0-LT Phase 2 baseline from the LT-trained 4D ablation, and note the 7.88 pp fill-rate trade-off.",
            None,
        ),
        (
            "Experimental Setup & 7 Baseline Policies (63-Day Holdout)",
            [
                "63 continuous days (2018-06-23..2018-08-24) x 53 SKUs x 3 seeds = 159 paired episodes.",
                "Statistical Unit: n = 53 SKU-level paired means; 10,000-replicate cluster bootstrap.",
                "Wilcoxon signed-rank + Holm-Bonferroni correction + paired permutation tests.",
                "Policies: ROP (Cont. & Matched {0..50}), (s,S) (Cont. & Matched), 4D DDQN, 4D Ablation, 8D DDQN.",
            ],
            "Explain why Phase 4 uses 63 days (causal daily replay needs no target_7) vs. Phase 1's 56-day forecast-origin test.",
            FIG4_DIR / "fig11_matched_action_vs_continuous.png",
        ),
        (
            "Comparative Results & Statistical Findings (Deterministic LT)",
            [
                "Best Reward & Cost: ROP_Matched_Action (-3,379.46 reward; 3,620.84 cost; 94.01% fill).",
                "Highest Unit Fill Rate: LT-DDQN 4D Ablation (95.11% fill; 1,789.35 holding/mo).",
                "Highest Turnover & Lowest Holding: Lead-Time DDQN 8D (17.95 turnover; 359.23 holding/mo).",
                "8D vs. 4D Ablation: +1,302.94 reward (p_perm=0.0265, p_Holm=0.0018); -7.88% fill rate.",
            ],
            "Emphasize that no single policy dominates all metrics; 8D excels at capital turnover while ROP_Matched_Action wins total cost/reward.",
            FIG4_DIR / "fig10_statistical_ci.png",
        ),
        (
            "Simulated Purchase-Order Workflow & Live Demo",
            [
                "SQLite purchase_orders table with atomic BEGIN IMMEDIATE transactions.",
                "Idempotent POST /purchase-orders (409 on payload conflict or capacity > 200).",
                "Zero-day due orders routed to due_for_delivery_qty and received before 8D inference.",
                "Verified E2E on bebes (LT=10d, inv=25): PO 30u -> in_transit_8_14=30 -> received -> inv=55.",
            ],
            "Clarify that POs are simulated internal DB records—not connected to external supplier ERPs.",
            FIG7_DIR / "fig_arch_4_po_lifecycle.png",
        ),
        (
            "Limitations & Discussion",
            [
                "Category-level aggregation (53 Olist categories) rather than SKU-level items.",
                "Ridge outperformed XGBoost on point accuracy; XGBoost retained for modularity.",
                "Parametric Normal lead-time noise used due to missing raw delivery timestamps.",
                "Discrete {0..50} actions, 150-episode RL budget, uncalibrated cost units.",
            ],
            "Discuss limitations transparently so reviewers see clear scientific boundaries and future research directions.",
            FIG4_DIR / "fig12_sku_paired_differences.png",
        ),
        (
            "Conclusion & Future Work",
            [
                "Delivered a verified, leak-free forecasting + 8D lead-time RL + simulated PO system.",
                "Demonstrated clear holding-cost vs. service-level trade-offs across 7 policies.",
                "34/34 automated pytest checks passing across Phases 1–5.1.",
                "Future: Hybrid Ridge+XGBoost quantile states, continuous PPO, real ERP/cost calibration.",
            ],
            "Conclude with the 34/34 verified test suite and future work in uncertainty-aware continuous RL.",
            FIG7_DIR / "fig_arch_5_e2e_workflow.png",
        ),
    ]

    # Minimal valid OOXML PresentationML builder
    content_types = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">',
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
        '<Default Extension="xml" ContentType="application/xml"/>',
        '<Default Extension="png" ContentType="image/png"/>',
        '<Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>',
        '<Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>',
        '<Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>',
        '<Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>',
    ]
    for i in range(1, len(slides_spec) + 1):
        content_types.append(f'<Override PartName="/ppt/slides/slide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>')
        content_types.append(f'<Override PartName="/ppt/notesSlides/notesSlide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.notesSlide+xml"/>')
    content_types.append("</Types>")

    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>'
        '</Relationships>'
    )

    pres_rels = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">',
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>',
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="theme/theme1.xml"/>',
    ]
    sld_ids = []
    for i in range(1, len(slides_spec) + 1):
        rid = f"rId{i + 2}"
        pres_rels.append(f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{i}.xml"/>')
        sld_ids.append(f'<p:sldId id="{255 + i}" r:id="{rid}"/>')
    pres_rels.append("</Relationships>")

    presentation_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
        '<p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>'
        f'<p:sldIdLst>{"".join(sld_ids)}</p:sldIdLst>'
        '<p:sldSz cx="12192000" cy="6858000"/>'
        '<p:notesSz cx="6858000" cy="9144000"/>'
        '</p:presentation>'
    )

    theme_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="Office Theme">'
        '<a:themeElements><a:clrScheme name="Office">'
        '<a:dk1><a:sysClr val="windowText" lastClr="000000"/></a:dk1>'
        '<a:lt1><a:sysClr val="window" lastClr="FFFFFF"/></a:lt1>'
        '<a:dk2><a:srgbClr val="1F497D"/></a:dk2><a:lt2><a:srgbClr val="EEECE1"/></a:lt2>'
        '<a:accent1><a:srgbClr val="4F81BD"/></a:accent1><a:accent2><a:srgbClr val="C0504D"/></a:accent2>'
        '<a:accent3><a:srgbClr val="9BBB59"/></a:accent3><a:accent4><a:srgbClr val="8064A2"/></a:accent4>'
        '<a:accent5><a:srgbClr val="4BACC6"/></a:accent5><a:accent6><a:srgbClr val="F79646"/></a:accent6>'
        '<a:hlink><a:srgbClr val="0000FF"/></a:hlink><a:folHlink><a:srgbClr val="800080"/></a:folHlink>'
        '</a:clrScheme><a:fontScheme name="Office">'
        '<a:majorFont><a:latin typeface="Calibri"/></a:majorFont>'
        '<a:minorFont><a:latin typeface="Calibri"/></a:minorFont>'
        '</a:fontScheme><a:fmtScheme name="Office"><a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:fillStyleLst>'
        '<a:lnStyleLst><a:ln w="9525"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln></a:lnStyleLst>'
        '<a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst>'
        '<a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:bgFillStyleLst>'
        '</a:fmtScheme></a:themeElements></a:theme>'
    )

    slide_master_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:sldMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
        '<p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        '<p:grpSpPr/></p:spTree></p:cSld>'
        '<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>'
        '<p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst>'
        '</p:sldMaster>'
    )
    slide_master_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>'
        '</Relationships>'
    )
    slide_layout_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:sldLayout xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" type="blank">'
        '<p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        '<p:grpSpPr/></p:spTree></p:cSld></p:sldLayout>'
    )
    slide_layout_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="../slideMasters/slideMaster1.xml"/>'
        '</Relationships>'
    )

    with zipfile.ZipFile(PPTX_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", "\n".join(content_types))
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("ppt/presentation.xml", presentation_xml)
        zf.writestr("ppt/_rels/presentation.xml.rels", "\n".join(pres_rels))
        zf.writestr("ppt/theme/theme1.xml", theme_xml)
        zf.writestr("ppt/slideMasters/slideMaster1.xml", slide_master_xml)
        zf.writestr("ppt/slideMasters/_rels/slideMaster1.xml.rels", slide_master_rels)
        zf.writestr("ppt/slideLayouts/slideLayout1.xml", slide_layout_xml)
        zf.writestr("ppt/slideLayouts/_rels/slideLayout1.xml.rels", slide_layout_rels)

        for idx, (title, bullets, notes, img_path) in enumerate(slides_spec, start=1):
            has_img = img_path is not None and Path(img_path).exists()
            body_w = "5700000" if has_img else "11000000"
            paras = "".join(
                f'<a:p><a:r><a:rPr lang="en-US" sz="1800"/><a:t>• {escape(b)}</a:t></a:r></a:p>'
                for b in bullets
            )
            pic_xml = ""
            s_rels = [
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">',
                '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>',
                f'<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesSlide" Target="../notesSlides/notesSlide{idx}.xml"/>',
            ]
            if has_img:
                media_name = f"image{idx}.png"
                zf.write(img_path, f"ppt/media/{media_name}")
                s_rels.append(f'<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="../media/{media_name}"/>')
                pic_xml = (
                    '<p:pic><p:nvPicPr><p:cNvPr id="4" name="Figure"/><p:cNvPicPr/><p:nvPr/></p:nvPicPr>'
                    '<p:blipFill><a:blip r:embed="rId3"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
                    '<p:spPr><a:xfrm><a:off x="6350000" y="1400000"/><a:ext cx="5400000" cy="4600000"/></a:xfrm>'
                    '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>'
                )
            s_rels.append("</Relationships>")

            slide_xml = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
                'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
                'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
                '<p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/>'
                '<p:sp><p:nvSpPr><p:cNvPr id="2" name="Title"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
                '<p:spPr><a:xfrm><a:off x="457200" y="274320"/><a:ext cx="11277600" cy="900000"/></a:xfrm></p:spPr>'
                f'<p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:r><a:rPr lang="en-US" sz="2600" b="1"/><a:t>{escape(title)}</a:t></a:r></a:p></p:txBody></p:sp>'
                '<p:sp><p:nvSpPr><p:cNvPr id="3" name="Body"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
                f'<p:spPr><a:xfrm><a:off x="457200" y="1350000"/><a:ext cx="{body_w}" cy="4900000"/></a:xfrm></p:spPr>'
                f'<p:txBody><a:bodyPr wrap="square"/><a:lstStyle/>{paras}</p:txBody></p:sp>'
                f'{pic_xml}'
                '</p:spTree></p:cSld></p:sld>'
            )

            notes_xml = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<p:notes xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
                'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
                'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
                '<p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/>'
                '<p:sp><p:nvSpPr><p:cNvPr id="2" name="Notes"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
                '<p:spPr><a:xfrm><a:off x="685800" y="685800"/><a:ext cx="5486400" cy="7772400"/></a:xfrm></p:spPr>'
                f'<p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:r><a:rPr lang="en-US"/><a:t>{escape(notes)}</a:t></a:r></a:p></p:txBody></p:sp>'
                '</p:spTree></p:cSld></p:notes>'
            )
            notes_rels = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                f'<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="../slides/slide{idx}.xml"/>'
                '</Relationships>'
            )

            zf.writestr(f"ppt/slides/slide{idx}.xml", slide_xml)
            zf.writestr(f"ppt/slides/_rels/slide{idx}.xml.rels", "\n".join(s_rels))
            zf.writestr(f"ppt/notesSlides/notesSlide{idx}.xml", notes_xml)
            zf.writestr(f"ppt/notesSlides/_rels/notesSlide{idx}.xml.rels", notes_rels)

    print(f"Generated 5 diagrams in {FIG7_DIR} and 12-slide deck: {PPTX_PATH}")


if __name__ == "__main__":
    generate_diagrams()
    build_pptx()
