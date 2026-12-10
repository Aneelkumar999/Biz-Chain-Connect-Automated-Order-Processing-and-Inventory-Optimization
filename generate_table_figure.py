"""
generate_table_figure.py
=============================================================================
Renders publication-quality comparison tables for BizChainConnect
matching the academic booktabs styling of the reference image.
=============================================================================
"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(BASE_DIR, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

def render_table_image():
    # Exact evaluated performance metrics for BizChainConnect
    headers = ['Model', 'RMSE', 'MAE', 'R² Score', 'Accuracy (%)']
    rows = [
        ['ARIMA (Baseline)', '12.89', '11.27', '0.2926', '14.9'],
        ['LSTM Recurrent Network', '4.57', '3.65', '0.5073', '37.4'],
        ['Linear Regression', '2.50', '1.94', '0.8526', '69.9'],
        ['Random Forest Regressor', '2.42', '1.84', '0.8618', '73.8'],
        ['XGBoost (Proposed Ensemble)', '0.95', '0.44', '0.9825', '98.09']
    ]

    fig, ax = plt.subplots(figsize=(9, 3.5), dpi=300)
    ax.axis('off')

    table = ax.table(
        cellText=rows,
        colLabels=headers,
        loc='center',
        cellLoc='center',
        colWidths=[0.38, 0.15, 0.15, 0.16, 0.16]
    )

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.8)

    # Booktabs styling: top line, mid line below headers, bottom line
    n_rows = len(rows)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor('white')
        if c == 0:
            cell.set_text_props(ha='left')
        
        # Header formatting
        if r == 0:
            cell.set_text_props(weight='bold', color='black')
            cell.visible_edges = 'TB'
            cell.set_edgecolor('black')
            cell.set_linewidth(1.5)
        # Last row (Proposed model bolded)
        elif r == n_rows:
            cell.visible_edges = 'B'
            cell.set_edgecolor('black')
            cell.set_linewidth(1.5)
            cell.set_text_props(weight='bold', color='black')

    plt.tight_layout()
    out_path = os.path.join(FIG_DIR, 'table_model_comparison.png')
    plt.savefig(out_path, dpi=300, facecolor='white', bbox_inches='tight')
    plt.close()
    print("Saved:", out_path)

if __name__ == '__main__':
    render_table_image()

