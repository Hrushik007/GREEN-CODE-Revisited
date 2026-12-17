#!/usr/bin/env python3

import os as _gc_os
GC_ROOT = _gc_os.environ.get('GC_ROOT') or _gc_os.path.abspath(_gc_os.path.join(_gc_os.path.dirname(_gc_os.path.abspath(__file__)), '..'))
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    print("=" * 60)
    print("Plotting Figure 9 Replication (OPT x JavaCorpus)")
    print("=" * 60)

    search_paths = [
        f"{GC_ROOT}/rq1_reproduction/results/replication/opt_java/eval_unified_all_configs.json",
        f"{GC_ROOT}/green_code_upstream/results/replication/opt_java/eval_unified_all_configs.json",
    ]

    results_file = None
    for p in search_paths:
        if os.path.exists(p):
            results_file = p
            break

    if not results_file:
        print("ERROR: eval_unified_all_configs.json not found!")
        print("Run eval_original_agent_thresholds.py first.")
        sys.exit(1)

    with open(results_file, 'r') as f:
        all_results = json.load(f)
    print(f"Loaded {len(all_results)} configs from {results_file}")

    output_dir = f"{GC_ROOT}/rq1_reproduction/results/figures"
    os.makedirs(output_dir, exist_ok=True)

    config_labels = [c['config'] for c in all_results]
    n_configs = len(config_labels)

    rougeL    = [c['rouge']['rougeL'] for c in all_results]
    bleu      = [c['bleu']['bleu'] for c in all_results]
    codebleu  = [c['codebleu']['codebleu'] for c in all_results]
    syntax    = [c['codebleu']['syntax_match_score'] for c in all_results]
    dataflow  = [c['codebleu']['dataflow_match_score'] for c in all_results]

    total_energy = [c['rest']['total_energy'] for c in all_results]
    total_time   = [c['rest']['total_time'] for c in all_results]
    throughput   = [c['rest']['mean_through'] for c in all_results]

    gc_blues = ['#b3cde3', '#8cb4d5', '#5a9ac6', '#3070a0', '#1a4e7f']
    colors = []
    gc_idx = 0
    for label in config_labels:
        if label == 'Base Model':
            colors.append('#e8956a')
        elif label == 'Full Model':
            colors.append('#cd4135')
        else:
            colors.append(gc_blues[gc_idx % len(gc_blues)])
            gc_idx += 1

    metric_names = ['rougeL', 'bleu', 'codebleu', 'syntax', 'dataflow']
    metric_data  = [rougeL, bleu, codebleu, syntax, dataflow]
    n_metrics = len(metric_names)

    fig, ax = plt.subplots(figsize=(14, 6))
    bar_width = 0.8 / n_configs
    group_width = n_configs * bar_width

    for i, (label, color) in enumerate(zip(config_labels, colors)):
        positions = np.arange(n_metrics) + i * bar_width - group_width / 2 + bar_width / 2
        values = [metric_data[m][i] for m in range(n_metrics)]
        ax.bar(positions, values, bar_width, label=label, color=color,
               edgecolor='white', linewidth=0.5)

    ax.set_ylabel('Score', fontsize=14, fontweight='bold')
    ax.set_xticks(np.arange(n_metrics))
    ax.set_xticklabels(metric_names, fontsize=13, fontstyle='italic')
    ax.legend(fontsize=9, loc='upper left', ncol=2, framealpha=0.9)
    ax.set_ylim(0, max(max(d) for d in metric_data) * 1.15)
    ax.grid(axis='y', linestyle='--', alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    fig.text(0.5, -0.02, '(a) Score metrics (RougeL, CodeBleu, Bleu)',
             ha='center', fontsize=12)
    plt.tight_layout()
    path_a = os.path.join(output_dir, 'replication_figure9a_scores.png')
    plt.savefig(path_a, dpi=300, bbox_inches='tight')
    print(f"Saved: {path_a}")
    plt.close()

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 5))
    x = np.arange(n_configs)

    ax1.bar(x, total_energy, color=colors, edgecolor='white', linewidth=0.5)
    ax1.set_ylabel('Total Energy [Ws]', fontsize=12, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(config_labels, fontsize=8, rotation=45, ha='right')
    ax1.grid(axis='y', linestyle='--', alpha=0.3)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    ax2.bar(x, total_time, color=colors, edgecolor='white', linewidth=0.5)
    ax2.set_ylabel('Total Time [s]', fontsize=12, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(config_labels, fontsize=8, rotation=45, ha='right')
    ax2.grid(axis='y', linestyle='--', alpha=0.3)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    ax3.bar(x, throughput, color=colors, edgecolor='white', linewidth=0.5)
    ax3.set_ylabel('Throughput [Tokens/s]', fontsize=12, fontweight='bold')
    ax3.set_xticks(x)
    ax3.set_xticklabels(config_labels, fontsize=8, rotation=45, ha='right')
    ax3.grid(axis='y', linestyle='--', alpha=0.3)
    ax3.spines['top'].set_visible(False)
    ax3.spines['right'].set_visible(False)

    fig.text(0.5, -0.02,
             '(b) Resource Consumption metrics (Energy, Time, Throughput)',
             ha='center', fontsize=12)
    plt.tight_layout()
    path_b = os.path.join(output_dir, 'replication_figure9b_resources.png')
    plt.savefig(path_b, dpi=300, bbox_inches='tight')
    print(f"Saved: {path_b}")
    plt.close()

    fig = plt.figure(figsize=(14, 10))

    ax_top = fig.add_axes([0.08, 0.45, 0.88, 0.48])
    for i, (label, color) in enumerate(zip(config_labels, colors)):
        positions = np.arange(n_metrics) + i * bar_width - group_width / 2 + bar_width / 2
        values = [metric_data[m][i] for m in range(n_metrics)]
        ax_top.bar(positions, values, bar_width, label=label, color=color,
                   edgecolor='white', linewidth=0.5)

    ax_top.set_ylabel('Score', fontsize=13, fontweight='bold')
    ax_top.set_xticks(np.arange(n_metrics))
    ax_top.set_xticklabels(metric_names, fontsize=13, fontstyle='italic')
    ax_top.legend(fontsize=9, loc='upper left', ncol=3, framealpha=0.9)
    ax_top.set_ylim(0, max(max(d) for d in metric_data) * 1.15)
    ax_top.grid(axis='y', linestyle='--', alpha=0.3)
    ax_top.spines['top'].set_visible(False)
    ax_top.spines['right'].set_visible(False)
    ax_top.set_title('(a) Score metrics (RougeL, CodeBleu, Bleu)', fontsize=12, pad=8)

    ax_b1 = fig.add_axes([0.08, 0.06, 0.26, 0.28])
    ax_b2 = fig.add_axes([0.40, 0.06, 0.26, 0.28])
    ax_b3 = fig.add_axes([0.72, 0.06, 0.26, 0.28])

    for ax, data, ylabel in [
        (ax_b1, total_energy, 'Total Energy [Ws]'),
        (ax_b2, total_time,   'Total Time [s]'),
        (ax_b3, throughput,   'Throughput [Tokens/s]')
    ]:
        ax.bar(x, data, color=colors, edgecolor='white', linewidth=0.5)
        ax.set_ylabel(ylabel, fontsize=10, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(config_labels, fontsize=7, rotation=45, ha='right')
        ax.grid(axis='y', linestyle='--', alpha=0.3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    fig.text(0.5, 0.36, '(b) Resource Consumption metrics (Energy, Time, Throughput)',
             ha='center', fontsize=12)

    combined_path = os.path.join(output_dir, 'replication_figure9_combined.png')
    plt.savefig(combined_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {combined_path}")
    plt.close()

    print(f"\n{'='*110}")
    print(f"{'Config':<14} {'RougeL':>8} {'BLEU':>8} {'CodeBLEU':>10} {'Syntax':>8} {'Dataflow':>10} "
          f"{'TotalE(Ws)':>12} {'TotalT(s)':>10} {'Thru(t/s)':>10}")
    print(f"{'-'*110}")
    for i, c in enumerate(all_results):
        print(f"{c['config']:<14} {rougeL[i]:>8.4f} {bleu[i]:>8.4f} "
              f"{codebleu[i]:>10.4f} {syntax[i]:>8.4f} {dataflow[i]:>10.4f} "
              f"{total_energy[i]:>12.1f} {total_time[i]:>10.1f} {throughput[i]:>10.1f}")

    full_idx = next((i for i, c in enumerate(all_results) if c['config'] == 'Full Model'), None)
    if full_idx is not None:
        full_e = total_energy[full_idx]
        full_t = total_time[full_idx]
        print(f"\nEnergy & Time Savings vs Full Model:")
        for i, c in enumerate(all_results):
            if c['config'].startswith('GC'):
                e_save = (1 - total_energy[i] / full_e) * 100
                t_save = (1 - total_time[i] / full_t) * 100
                print(f"  {c['config']}: Energy {e_save:+.1f}% | Time {t_save:+.1f}%")
    print(f"{'='*110}")

    print(f"\nFig. 9: Results of OPT on JavaCorpus, with different GC agent")
    print(f"thresholds T and baselines.")


if __name__ == "__main__":
    main()
