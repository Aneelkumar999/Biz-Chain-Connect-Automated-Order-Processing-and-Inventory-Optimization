import os
import subprocess

html_path = r"c:\Users\anilk\bizchainconnect\paper_springer_format.html"
with open(html_path, "r", encoding="utf-8") as f:
    content = f.read()

# Replace image placeholder boxes with actual <img> tags
import re

for i in range(1, 12):
    # Find placeholder pattern
    pattern = rf'<div class="image-placeholder-box">\s*<div class="placeholder-title">\[ Figure {i} Placeholder \].*?</div>\s*</div>'
    
    # Map figure index to actual image filename
    fig_names = {
        1: "fig1_workflow.png",
        2: "fig2_preprocessed_dataset.png",
        3: "fig3_ensemble_pipeline.png",
        4: "fig4_dashboard_ui.png",
        5: "fig5_metrics_terminal.png",
        6: "fig6_accuracy_comparison.png",
        7: "fig7_r2_comparison.png",
        8: "fig8_residual_distribution.png",
        9: "fig9_actual_vs_predicted.png",
        10: "fig10_shap_summary.png",
        11: "fig11_learning_curves.png"
    }
    
    img_tag = f'<img src="figures/{fig_names[i]}" alt="Fig {i}" style="max-width: 90%; max-height: 280px; object-fit: contain; border: 0.5pt solid #ccc; border-radius: 3px; margin: 4px auto; display: block;">'
    content = re.sub(pattern, img_tag, content, flags=re.DOTALL)

out_html = r"c:\Users\anilk\bizchainconnect\paper_with_figures.html"
with open(out_html, "w", encoding="utf-8") as f:
    f.write(content)

print("Saved paper_with_figures.html")

# Render to PDF using Edge
pdf_path = r"c:\Users\anilk\bizchainconnect\paper_with_figures.pdf"
edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

cmd = [
    edge,
    "--headless",
    "--disable-gpu",
    "--run-all-compositor-stages-before-draw",
    f"--print-to-pdf={pdf_path}",
    out_html
]

subprocess.run(cmd, check=True)
print("Saved paper_with_figures.pdf")

