# Phase 7 Conference-Readiness Checklist

| Item | Status | Location / Notes |
|---|---|---|
| **Primary LaTeX Manuscript** | Complete (Draft) | [`paper_conference_v2.tex`](file:///c:/Users/anilk/bizchainconnect/paper_conference_v2.tex) |
| **Markdown Manuscript** | Complete | [`RESEARCH_PAPER_CONFERENCE_V2.md`](file:///c:/Users/anilk/bizchainconnect/RESEARCH_PAPER_CONFERENCE_V2.md) |
| **Compiled Paper PDF** | **Blocked (No LaTeX Compiler)** | `pdflatex`, `latexmk`, `xelatex`, `tectonic` not installed; compile in Overleaf/TeX Live |
| **References Status** | Verified Titles/Authors; DOIs Pending | 6 primary refs; verify publisher DOIs before camera-ready |
| **Author & Affiliation Metadata** | **Pending User Input** | Marked as placeholders in `paper_conference_v2.tex` & `conference_slides.pptx` |
| **Conference Slide Deck (12 slides)** | Complete | [`conference_slides.pptx`](file:///c:/Users/anilk/bizchainconnect/conference_slides.pptx) (with presenter notes) |
| **PDF Slide Export** | **Blocked (No LibreOffice/PowerPoint CLI)** | Export from PowerPoint or LibreOffice (`soffice --headless --convert-to pdf`) |
| **Presentation Script** | Complete | [`files/PHASE7_PRESENTATION_SCRIPT.md`](file:///c:/Users/anilk/bizchainconnect/files/PHASE7_PRESENTATION_SCRIPT.md) (8–10 min + 4 min) |
| **Live Demo Runbook** | Complete | [`files/PHASE7_DEMO_RUNBOOK.md`](file:///c:/Users/anilk/bizchainconnect/files/PHASE7_DEMO_RUNBOOK.md) (isolated `demo_bizchain.db`) |
| **Offline Demo Fallback** | Complete | [`files/PHASE7_DEMO_FALLBACK.md`](file:///c:/Users/anilk/bizchainconnect/files/PHASE7_DEMO_FALLBACK.md) |
| **Reviewer Q&A (26 Q&As)** | Complete | [`files/PHASE7_REVIEWER_QA.md`](file:///c:/Users/anilk/bizchainconnect/files/PHASE7_REVIEWER_QA.md) |
| **Architecture Diagrams (5 PNGs)** | Complete | [`figures/phase7/`](file:///c:/Users/anilk/bizchainconnect/figures/phase7/) (`fig_arch_1..5.png`) |
| **Automated Test Suite** | Complete (`34 passed`) | `.\.venv-run\Scripts\python.exe -m pytest tests/ -v` |
| **Remaining Manual Actions** | User Action Required | Fill author/affiliation fields, compile LaTeX PDF, export slides PDF, visual browser check |
