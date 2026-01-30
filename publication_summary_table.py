"""
Publication-Ready Summary Table of All Bifurcation Analysis Findings
=====================================================================
Generates a formatted table figure and CSV consolidating every analysis.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import os

OUTPUT_DIR = r"C:\Users\a1hul\OneDrive\Desktop\EEG\bifurcation_analysis"

# =============================================================================
# All results collected from the analysis pipeline
# =============================================================================

# --- Table 1: Transition-Locked Grand Average Model Comparison ---
table1_data = [
    # transition, n, CGI_lin_r2, CGI_tanh_r2, CGI_best, LZc_lin_r2, LZc_tanh_r2, LZc_best, agree
    ('Wake\u2192N1', 104, 0.441, 0.847, 'tanh', 0.129, 0.487, 'tanh', True),
    ('N1\u2192N2',   173, 0.600, 0.840, 'tanh', 0.274, 0.582, 'tanh', True),
    ('N2\u2192N3',   203, 0.671, 0.792, 'tanh', 0.600, 0.766, 'tanh', True),
    ('N3\u2192N2',   183, 0.127, 0.406, 'tanh', 0.068, 0.235, 'tanh', True),
    ('N2\u2192N1',    76, 0.283, 0.282, 'linear', 0.268, 0.556, 'tanh', False),
    ('N1\u2192Wake',  34, 0.228, 0.529, 'tanh', 0.222, 0.406, 'tanh', True),
]

# --- Table 2: Hysteresis ---
table2_data = [
    # boundary, CGI_area, CGI_null_z, CGI_p, LZc_area, LZc_null_z, LZc_p
    ('N1\u2194N2', 3204, 24.7, '<0.0001', 6.0, -0.3, '0.499'),
    ('N2\u2194N3', 107, 3.0, '0.014', 9.9, 3.3, '0.008'),
]

# --- Table 3: Within-Subject Consistency ---
table3_data = [
    # transition, tanh_wins (out of 10), pct, bootstrap_pct, bootstrap_CI
    ('Wake\u2192N1', '10/10', '100%', '\u2014', '\u2014'),
    ('N1\u2192N2',   '7/10',  '70%',  '98.3%', '[97.5, 99.1]'),
    ('N2\u2192N3',   '5/10',  '50%',  '100%',  '[100, 100]'),
    ('N3\u2192N2',   '4/10',  '40%',  '\u2014', '\u2014'),
    ('N2\u2192N1',   '1/10',  '10%',  '\u2014', '\u2014'),
    ('N1\u2192Wake', '2/10',  '20%',  '\u2014', '\u2014'),
]

# --- Table 4: Spindle-CGI Coupling ---
table4_data = [
    ('Mean lag', '\u221245.9 \u00b1 11.4 s'),
    ('t-test vs zero', 't = \u22124.03, p = 0.0001'),
    ('Trials spindles lead', '71.1% (123/173)'),
    ('Bootstrap 95% CI', '[\u221262.4, \u221230.7] s'),
    ('CI excludes zero', 'YES'),
    ('Density\u2013CGI change r', '0.074 (p = 0.34, n.s.)'),
    ('Timing correlation r', '\u22120.070 (p = 0.36, n.s.)'),
    ('Subjects with spindles leading', '10/10 (60\u201385%)'),
]

# --- Table 5: CGI-LZc Convergence ---
table5_data = [
    ('Overall', '\u22120.467', '<10\u207B\u00B3\u2070\u2070', '15,460'),
    ('Wake', '+0.361', '1.1\u00d710\u207B\u2074\u00B3', '1,380'),
    ('N1', '+0.253', '2.1\u00d710\u207B\u2075\u2077', '3,870'),
    ('N2', '\u22120.538', '<10\u207B\u00B3\u2070\u2070', '6,350'),
    ('N3', '+0.744', '<10\u207B\u00B3\u2070\u2070', '3,860'),
]

# --- Table 6: Critical Slowing Down ---
table6_data = [
    # transition, var_slope, var_p, detected, ac_slope, ac_p, detected
    ('Wake\u2192N1', '+0.006', '0.650', 'No', '\u22120.000', '0.936', 'No'),
    ('N1\u2192N2',   '~0.000', '0.142', 'No', '\u22120.000', '0.137', 'No'),
    ('N2\u2192N3',   '\u22120.003', '0.013', 'No', '+0.000', '0.958', 'No'),
    ('N3\u2192N2',   '\u22120.000', '0.524', 'No', '\u22120.000', '0.174', 'No'),
    ('N2\u2192N1',   '\u22120.009', '0.037', 'No', '\u22120.000', '0.731', 'No'),
    ('N1\u2192Wake', '\u22120.030', '0.578', 'No', '\u22120.000', '1.000', 'No'),
]


# =============================================================================
# BUILD THE FIGURE
# =============================================================================

fig = plt.figure(figsize=(22, 30))
fig.patch.set_facecolor('white')

# We'll use a vertical stack of axes, one per table
n_tables = 7  # 6 tables + title block
heights = [0.06, 0.14, 0.08, 0.14, 0.16, 0.12, 0.14]  # proportional
cumulative = [0]
for h in heights:
    cumulative.append(cumulative[-1] + h)
total = cumulative[-1]
# Normalize
positions = [(1 - c/total) for c in cumulative]

def make_table_ax(fig, idx, title):
    top = positions[idx] - 0.01
    bot = positions[idx+1] + 0.01
    ax = fig.add_axes([0.04, bot, 0.92, top - bot])
    ax.axis('off')
    return ax

# --- TITLE BLOCK ---
ax0 = fig.add_axes([0.04, positions[1], 0.92, positions[0] - positions[1]])
ax0.axis('off')
ax0.text(0.5, 0.7, 'Bifurcation Signatures in Sleep-Stage Transitions',
         ha='center', va='center', fontsize=20, fontweight='bold',
         transform=ax0.transAxes)
ax0.text(0.5, 0.25,
         '10 subjects  \u00b7  Sleep-EDF dataset  \u00b7  EEG Fpz-Cz & Pz-Oz  \u00b7  '
         'CGI = $\\sqrt{\\varphi \\cdot \\rho}$ \u00d7 10  \u00b7  \u00b1300 s window  \u00b7  30 s epochs',
         ha='center', va='center', fontsize=11, color='#444444',
         transform=ax0.transAxes)

# --- TABLE 1: Model Comparison ---
ax1 = make_table_ax(fig, 1, '')
ax1.text(0.0, 1.0, 'Table 1.  Transition-Locked Grand Average: Model Comparison (Linear vs Tanh)',
         fontsize=13, fontweight='bold', va='top', transform=ax1.transAxes)

cols1 = ['Transition', 'n', 'CGI\nLinear R\u00b2', 'CGI\nTanh R\u00b2', 'CGI\nBest',
         'LZc\nLinear R\u00b2', 'LZc\nTanh R\u00b2', 'LZc\nBest', 'Converge']
rows1 = []
for t, n, cl, ct, cb, ll, lt, lb, ag in table1_data:
    rows1.append([t, str(n), f'{cl:.3f}', f'{ct:.3f}', cb.upper(),
                  f'{ll:.3f}', f'{lt:.3f}', lb.upper(),
                  '\u2713' if ag else '\u2717'])

cell_colors1 = []
for row_data in table1_data:
    row_colors = ['white'] * 9
    # Highlight best model cells
    if row_data[4] == 'tanh':
        row_colors[3] = '#c7e9c0'  # green for winning tanh
    else:
        row_colors[2] = '#c7e9c0'
    if row_data[7] == 'tanh':
        row_colors[6] = '#c7e9c0'
    else:
        row_colors[5] = '#c7e9c0'
    row_colors[8] = '#c7e9c0' if row_data[8] else '#fddbc7'
    cell_colors1.append(row_colors)

t1 = ax1.table(cellText=rows1, colLabels=cols1, cellLoc='center', loc='upper center',
               cellColours=cell_colors1, colWidths=[0.11, 0.05, 0.09, 0.09, 0.07,
                                                     0.09, 0.09, 0.07, 0.08])
t1.auto_set_font_size(False); t1.set_fontsize(10); t1.scale(1, 1.6)
for j in range(len(cols1)):
    t1[0, j].set_facecolor('#2c3e50'); t1[0, j].set_text_props(color='white', fontweight='bold', fontsize=9)
    t1[0, j].set_height(0.12)

# --- TABLE 2: Hysteresis ---
ax2 = make_table_ax(fig, 2, '')
ax2.text(0.0, 1.0, 'Table 2.  Hysteresis: Permutation Test (1000 shuffles)',
         fontsize=13, fontweight='bold', va='top', transform=ax2.transAxes)

cols2 = ['Boundary', 'CGI Area', 'CGI z', 'CGI p', 'LZc Area', 'LZc z', 'LZc p']
rows2 = []
cell_colors2 = []
for b, ca, cz, cp, la, lz, lp in table2_data:
    rows2.append([b, f'{ca:,.0f}', f'{cz:.1f}', cp, f'{la:.1f}', f'{lz:.1f}', lp])
    rc = ['white'] * 7
    rc[3] = '#c7e9c0' if 'e' in cp or '<' in cp else '#fddbc7'
    rc[6] = '#c7e9c0' if float(lp) < 0.05 else '#fddbc7'
    cell_colors2.append(rc)

t2 = ax2.table(cellText=rows2, colLabels=cols2, cellLoc='center', loc='upper center',
               cellColours=cell_colors2, colWidths=[0.11, 0.10, 0.08, 0.10, 0.10, 0.08, 0.10])
t2.auto_set_font_size(False); t2.set_fontsize(10); t2.scale(1, 1.6)
for j in range(len(cols2)):
    t2[0, j].set_facecolor('#2c3e50'); t2[0, j].set_text_props(color='white', fontweight='bold', fontsize=9)

# --- TABLE 3: Within-Subject ---
ax3 = make_table_ax(fig, 3, '')
ax3.text(0.0, 1.0, 'Table 3.  Within-Subject Consistency: Per-Subject Model Winner & Bootstrap',
         fontsize=13, fontweight='bold', va='top', transform=ax3.transAxes)

cols3 = ['Transition', 'Tanh Wins\n(of 10 subjects)', '%', 'Bootstrap %\n(1000 resamples)', 'Bootstrap\n95% CI']
rows3 = [[t, tw, p, bp, bc] for t, tw, p, bp, bc in table3_data]
cell_colors3 = []
for t, tw, p, bp, bc in table3_data:
    rc = ['white'] * 5
    pct = int(p.replace('%', ''))
    if pct >= 70: rc[2] = '#c7e9c0'
    elif pct >= 40: rc[2] = '#ffffbf'
    else: rc[2] = '#fddbc7'
    cell_colors3.append(rc)

t3 = ax3.table(cellText=rows3, colLabels=cols3, cellLoc='center', loc='upper center',
               cellColours=cell_colors3, colWidths=[0.11, 0.14, 0.07, 0.16, 0.14])
t3.auto_set_font_size(False); t3.set_fontsize(10); t3.scale(1, 1.6)
for j in range(len(cols3)):
    t3[0, j].set_facecolor('#2c3e50'); t3[0, j].set_text_props(color='white', fontweight='bold', fontsize=9)
    t3[0, j].set_height(0.09)

# --- TABLE 4: Spindle-CGI Coupling ---
ax4 = make_table_ax(fig, 4, '')
ax4.text(0.0, 1.0, 'Table 4.  Spindle-CGI Coupling: N1\u2192N2 Transitions (n = 173)',
         fontsize=13, fontweight='bold', va='top', transform=ax4.transAxes)

cols4 = ['Measure', 'Value']
rows4 = [[m, v] for m, v in table4_data]
cell_colors4 = []
for m, v in table4_data:
    rc = ['white', 'white']
    if 'YES' in v or 'p = 0.0001' in v or '10/10' in v:
        rc[1] = '#c7e9c0'
    elif 'n.s.' in v:
        rc[1] = '#fddbc7'
    cell_colors4.append(rc)

t4 = ax4.table(cellText=rows4, colLabels=cols4, cellLoc='left', loc='upper center',
               cellColours=cell_colors4, colWidths=[0.28, 0.35])
t4.auto_set_font_size(False); t4.set_fontsize(10); t4.scale(1, 1.5)
for j in range(len(cols4)):
    t4[0, j].set_facecolor('#2c3e50'); t4[0, j].set_text_props(color='white', fontweight='bold', fontsize=9)

# --- TABLE 5: CGI-LZc Convergence ---
ax5 = make_table_ax(fig, 5, '')
ax5.text(0.0, 1.0, 'Table 5.  CGI\u2013LZc Epoch-Level Correlation by Sleep Stage',
         fontsize=13, fontweight='bold', va='top', transform=ax5.transAxes)

cols5 = ['Stage/Scope', 'Pearson r', 'p-value', 'n epochs']
rows5 = [[s, r, p, n] for s, r, p, n in table5_data]
cell_colors5 = []
for s, r, p, n in table5_data:
    rc = ['white'] * 4
    rv = float(r.replace('+', '').replace('\u2212', '-'))
    if abs(rv) > 0.5: rc[1] = '#c7e9c0'
    elif abs(rv) > 0.2: rc[1] = '#ffffbf'
    cell_colors5.append(rc)

t5 = ax5.table(cellText=rows5, colLabels=cols5, cellLoc='center', loc='upper center',
               cellColours=cell_colors5, colWidths=[0.12, 0.10, 0.16, 0.10])
t5.auto_set_font_size(False); t5.set_fontsize(10); t5.scale(1, 1.6)
for j in range(len(cols5)):
    t5[0, j].set_facecolor('#2c3e50'); t5[0, j].set_text_props(color='white', fontweight='bold', fontsize=9)

# --- TABLE 6: Critical Slowing Down ---
ax6 = make_table_ax(fig, 6, '')
ax6.text(0.0, 1.0, 'Table 6.  Critical Slowing Down: Variance Inflation & Autocorrelation',
         fontsize=13, fontweight='bold', va='top', transform=ax6.transAxes)

cols6 = ['Transition', 'Var Slope', 'Var p', 'Var\nDetected',
         'AC Slope', 'AC p', 'AC\nDetected']
rows6 = [[t, vs, vp, vd, acs, acp, acd] for t, vs, vp, vd, acs, acp, acd in table6_data]
cell_colors6 = [['white', 'white', 'white', '#fddbc7', 'white', 'white', '#fddbc7']
                for _ in table6_data]

t6 = ax6.table(cellText=rows6, colLabels=cols6, cellLoc='center', loc='upper center',
               cellColours=cell_colors6, colWidths=[0.11, 0.09, 0.08, 0.07, 0.09, 0.08, 0.07])
t6.auto_set_font_size(False); t6.set_fontsize(10); t6.scale(1, 1.6)
for j in range(len(cols6)):
    t6[0, j].set_facecolor('#2c3e50'); t6[0, j].set_text_props(color='white', fontweight='bold', fontsize=9)
    t6[0, j].set_height(0.09)

# --- Bottom annotation ---
fig.text(0.5, 0.005,
         'Green = significant / confirmed  \u00b7  Yellow = moderate  \u00b7  '
         'Red = not significant / not detected  \u00b7  '
         '\u2713 = CGI and LZc agree  \u00b7  \u2717 = disagree\n'
         'All analyses: 10 subjects, Sleep-EDF cassette dataset, EEG channels Fpz-Cz & Pz-Oz, '
         '\u00b1300 s window, 30 s epochs, CGI = \u221a(\u03c6\u00b7\u03c1)\u00d710 with \u03c1=1.0',
         ha='center', va='bottom', fontsize=9, color='#666666', style='italic')

fig_path = os.path.join(OUTPUT_DIR, 'publication_summary_tables.png')
plt.savefig(fig_path, dpi=200, bbox_inches='tight', facecolor='white')
plt.close()
print(f"Figure saved: {fig_path}")

# Also save as PDF
fig2_path = os.path.join(OUTPUT_DIR, 'publication_summary_tables.pdf')
# Re-render for PDF
fig2 = plt.figure(figsize=(22, 30))
fig2.patch.set_facecolor('white')
img = plt.imread(fig_path)
ax_img = fig2.add_axes([0, 0, 1, 1])
ax_img.imshow(img)
ax_img.axis('off')
fig2.savefig(fig2_path, bbox_inches='tight', dpi=200)
plt.close()
print(f"PDF saved: {fig2_path}")

# =============================================================================
# CSV: Machine-readable consolidated summary
# =============================================================================

rows_csv = []

# Model comparison
for t, n, cl, ct, cb, ll, lt, lb, ag in table1_data:
    rows_csv.append({
        'analysis': 'Model Comparison',
        'transition': t, 'n': n,
        'metric_1': 'CGI_linear_R2', 'value_1': cl,
        'metric_2': 'CGI_tanh_R2', 'value_2': ct,
        'metric_3': 'CGI_best', 'value_3': cb,
        'metric_4': 'LZc_linear_R2', 'value_4': ll,
        'metric_5': 'LZc_tanh_R2', 'value_5': lt,
        'metric_6': 'LZc_best', 'value_6': lb,
        'converge': ag,
    })

# Hysteresis
for b, ca, cz, cp, la, lz, lp in table2_data:
    rows_csv.append({
        'analysis': 'Hysteresis',
        'transition': b, 'n': '',
        'metric_1': 'CGI_area', 'value_1': ca,
        'metric_2': 'CGI_z', 'value_2': cz,
        'metric_3': 'CGI_p', 'value_3': cp,
        'metric_4': 'LZc_area', 'value_4': la,
        'metric_5': 'LZc_z', 'value_5': lz,
        'metric_6': 'LZc_p', 'value_6': lp,
        'converge': '',
    })

pd.DataFrame(rows_csv).to_csv(os.path.join(OUTPUT_DIR, 'publication_summary.csv'), index=False)
print(f"CSV saved: {os.path.join(OUTPUT_DIR, 'publication_summary.csv')}")
