import fist_paths as _fp
"""
dataset_figures.py - Thesis Section 2.1.2 Dataset Visualization

Generates academic-style pie charts and bar charts.
Output: PNG files (800 DPI)

Usage:
    python dataset_figures.py --output-dir ./figures
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os
import argparse

# =====================================================================
# Global Academic Style
# =====================================================================
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 11,
    'axes.titlesize': 18,
    'axes.labelsize': 17,
    'legend.fontsize': 10,
    'figure.dpi': 800,
    'savefig.dpi': 800,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
    'axes.linewidth': 0.8,
})

# Academic color palette
COLORS_MAIN = [
    '#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B3',
    '#937860', '#DA8BC3', '#8C8C8C', '#CCB974', '#64B5CD',
]
COLORS_TWO = ['#4C72B0', '#DD8452']
COLORS_THREE = ['#4C72B0', '#55A868', '#C44E52']


def pie_chart(ax, sizes, labels, colors, title, show_pct_threshold=2.0):
    """Academic-style pie chart"""
    def autopct_func(pct):
        return f'{pct:.1f}%' if pct >= show_pct_threshold else ''

    wedges, texts, autotexts = ax.pie(
        sizes, labels=None, autopct=autopct_func,
        colors=colors[:len(sizes)],
        startangle=90, counterclock=False,
        wedgeprops={'linewidth': 0.6, 'edgecolor': 'white'},
        pctdistance=0.75,
        textprops={'fontsize': 9},
    )
    for at in autotexts:
        at.set_fontsize(8)
        at.set_color('#333333')

    ax.set_title(title, fontsize=12, fontweight='bold', pad=12)

    legend_labels = [f'{l} ({s:,})' for l, s in zip(labels, sizes)]
    ax.legend(wedges, legend_labels, loc='center left',
              bbox_to_anchor=(1.0, 0.5), fontsize=8, frameon=False)


def figure1_nist20_overview(output_dir):
    """Figure 1: NIST20 Dataset Overview (2x2)"""
    fig, axes = plt.subplots(2, 2, figsize=(9, 7))
    # fig.suptitle('NIST20 Dataset Statistics Overview', fontsize=18, fontweight='bold', y=0.98)

    # (a) Data Split
    split_sizes = [436688, 81941, 27003]
    split_labels = ['Train', 'Validation', 'Test']
    pie_chart(axes[0, 0], split_sizes, split_labels, COLORS_THREE,
              '(a) Data Split')

    # (b) Adduct Type
    adduct_sizes = [278198, 109132, 74972, 31957, 14323, 11363, 9922, 7779, 7223, 763]
    adduct_labels = ['[M+H]+', '[M-H]-', '[M-H2O+H]+', '[M+Na]+',
                     '[M-H4O2+H]+', '[M-H-CO2]-', '[M-H2O-H]-',
                     '[M+H3N+H]+', '[M+Cl]-', '[M+K]+']
    pie_chart(axes[0, 1], adduct_sizes, adduct_labels, COLORS_MAIN,
              '(b) Adduct Type Distribution')

    # (c) Mass Range
    mass_sizes = [98450, 341842, 80449, 16644, 5171, 3076]
    mass_labels = ['<200 Da', '200-400 Da', '400-600 Da',
                   '600-800 Da', '800-1000 Da', '1000-1500 Da']
    pie_chart(axes[1, 0], mass_sizes, mass_labels, COLORS_MAIN[:6],
              '(c) Exact Mass Distribution')

    # (d) Instrument Type
    inst_sizes = [516177, 29455]
    inst_labels = ['HCD (Orbitrap)', 'Q-TOF']
    pie_chart(axes[1, 1], inst_sizes, inst_labels, COLORS_TWO,
              '(d) Instrument Type Distribution')

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    path = os.path.join(output_dir, 'fig_nist20_overview.png')
    plt.savefig(path, dpi=800)
    plt.close()
    print(f"  Saved: {path}")


def figure2_hmdb_overview(output_dir):
    """Figure 2: HMDB Predicted Dataset Overview (1x2)"""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.suptitle('HMDB ICEBERG Predicted Spectra Overview', fontsize=18, fontweight='bold', y=1.02)

    # (a) Adduct Type
    adduct_sizes = [564240, 564207]
    adduct_labels = ['[M+H]+ (Positive)', '[M-H]- (Negative)']
    pie_chart(axes[0], adduct_sizes, adduct_labels, COLORS_TWO,
              '(a) Adduct Type Distribution')

    # (b) Collision Energy
    ce_sizes = [376149, 376149, 376149]
    ce_labels = ['CE = 20 eV', 'CE = 35 eV', 'CE = 50 eV']
    pie_chart(axes[1], ce_sizes, ce_labels, COLORS_THREE,
              '(b) Collision Energy Distribution')

    plt.tight_layout()
    path = os.path.join(output_dir, 'fig_hmdb_overview.png')
    plt.savefig(path, dpi=800)
    plt.close()
    print(f"  Saved: {path}")


def figure3_cross_dataset(output_dir):
    """Figure 3: Cross-dataset Compound Coverage"""
    fig, ax = plt.subplots(figsize=(8, 4))

    categories = ['Combined Total', 'HMDB Only', 'NIST20 Only', 'Overlap']
    values = [190284, 164206, 25788, 290]
    colors = ['#4C72B0', '#DD8452', '#55A868', '#C44E52']

    bars = ax.barh(categories, values, color=colors, height=0.55,
                   edgecolor='white', linewidth=0.5)

    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 2000, bar.get_y() + bar.get_height()/2,
                f'{val:,}', va='center', ha='left', fontsize=10, color='#333333')

    ax.set_xlabel('Number of Compounds (InChIKey First 14 Characters)', fontsize=14)
    ax.set_title('NIST20 vs HMDB Compound Coverage Comparison',
                 fontsize=16, fontweight='bold')
    ax.set_xlim(0, max(values) * 1.15)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    path = os.path.join(output_dir, 'fig_cross_dataset.png')
    plt.savefig(path, dpi=800)
    plt.close()
    print(f"  Saved: {path}")


def figure4_ion_mode(output_dir):
    """Figure 4: NIST20 Ion Mode Distribution"""
    fig, ax = plt.subplots(figsize=(5, 4.5))

    sizes = [407992, 137640]
    labels = ['Positive Mode (+)', 'Negative Mode (-)']
    pie_chart(ax, sizes, labels, COLORS_TWO,
              'NIST20 Ionization Mode Distribution')

    plt.tight_layout()
    path = os.path.join(output_dir, 'fig_ion_mode.png')
    plt.savefig(path, dpi=800)
    plt.close()
    print(f"  Saved: {path}")


def figure5_combined_scale(output_dir):
    """Figure 5: Unified Index Library Scale"""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # (a) Spectra count
    ax = axes[0]
    x = ['NIST20\n(Experimental)', 'HMDB\n(Predicted)', 'Unified Index']
    values = [545632, 1128447, 1674079]
    colors = ['#4C72B0', '#DD8452', '#55A868']
    bars = ax.bar(x, values, color=colors, width=0.5,
                  edgecolor='white', linewidth=0.5)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20000,
                f'{val:,}', ha='center', va='bottom', fontsize=12, color='#333333')
    ax.set_ylabel('Number of Spectra', fontsize=14)
    ax.set_title('(a) Spectra Scale', fontsize=16, fontweight='bold')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_ylim(0, max(values) * 1.15)

    # (b) Compound count
    ax = axes[1]
    x = ['NIST20\n(Experimental)', 'HMDB\n(Predicted)', 'Unified Index']
    values = [26078, 164496, 190284]
    bars = ax.bar(x, values, color=colors, width=0.5,
                  edgecolor='white', linewidth=0.5)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2000,
                f'{val:,}', ha='center', va='bottom', fontsize=12, color='#333333')
    ax.set_ylabel('Number of Compounds (InChIKey-14)', fontsize=14)
    ax.set_title('(b) Compound Coverage', fontsize=16, fontweight='bold')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_ylim(0, max(values) * 1.15)

    fig.suptitle('Unified Index Library Scale', fontsize=18, fontweight='bold', y=1.02)
    plt.tight_layout()
    path = os.path.join(output_dir, 'fig_combined_scale.png')
    plt.savefig(path, dpi=800)
    plt.close()
    print(f"  Saved: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate dataset figures for thesis")
    parser.add_argument('--output-dir', type=str, default=_fp.LEGACY_ROOT + '/SpectralVec/spectral_encoder_v3/data_preprocess/figures',
                        help='Output directory for figures')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("Generating thesis dataset figures (800 DPI)...\n")

    figure1_nist20_overview(args.output_dir)
    figure2_hmdb_overview(args.output_dir)
    figure3_cross_dataset(args.output_dir)
    figure4_ion_mode(args.output_dir)
    figure5_combined_scale(args.output_dir)

    print(f"\nAll figures saved to: {args.output_dir}/")
