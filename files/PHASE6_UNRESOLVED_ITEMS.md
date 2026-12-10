# Phase 6 Unresolved Items & Manual Verification Checklist

1. **Author Names, ORCIDs, Affiliations & Acknowledgements:** Left as placeholders in `paper_conference_v2.tex` and `RESEARCH_PAPER_CONFERENCE_V2.md` to avoid inventing personal/institutional details. Must be filled in by the authors before submission.
2. **LaTeX PDF Compilation:** `pdflatex` / `bibtex` are not installed on this machine, so `paper_conference_v2.tex` could not be compiled to PDF locally. Compile in Overleaf or a local TeX Live / MiKTeX installation with `llncs.cls`.
3. **Reference DOI / URL Verification:** Primary bibliographic entries in `paper_conference_v2.tex` (`Silver et al. 2016`, `Lee et al. 1997`, `Chen & Guestrin 2016`, `van Hasselt et al. 2016`, `Mnih et al. 2015`, `Holm 1979`) are standard published works, but exact DOIs/ISBNs should be verified against publisher records before camera-ready submission.
4. **Live Streamlit Browser Rendering:** Verified via `py_compile` and FastAPI `TestClient` tests; visual browser walkthrough of the Streamlit UI should be performed before live conference demo.
5. **Over-Capacity Delivery Handling in Operations:** In Phase 5.1, `receive_purchase_order` rejects receipts that would exceed `MAX_INVENTORY = 200` (`409 Conflict`) to prevent silent stock truncation; operational policy for overflow storage/returns remains outside current scope.
