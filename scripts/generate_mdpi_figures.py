#!/usr/bin/env python3
"""
Vector-Shield: Publication-Grade 300-DPI Figure Generator for MDPI Mathematics
Follows MDPI formatting rules: no internal plot titles (captions are placed in LaTeX),
high contrast, colorblind-safe palette, 300 DPI PNG + vector PDF exports.
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

OUT_DIR = "manuscript/MDPI_template/figures"
os.makedirs(OUT_DIR, exist_ok=True)


def fig1_roc_and_tradeoff():
    with open("data/genuine_experimental_results.json", "r") as f:
        res = json.load(f)
    roc = np.load("data/roc_curves_20k.npz")
    comp = res["comparative_test_results"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4))

    # Panel A: ROC Curves
    curves = [
        ("Vector-Shield Hybrid Cascade", roc["fpr_cas"], roc["tpr_cas"], comp["VectorShield_Cascade_Full3k"]["roc_auc"], "#0f766e", 2.4, "-"),
        ("Stage 2 Embedding MLP (384-D)", roc["fpr_e"], roc["tpr_e"], comp["Stage2_Embedding_MLP_384D"]["roc_auc"], "#2563eb", 1.8, "--"),
        ("Stage 1 Multi-Centroid LOF (K=32)", roc["fpr_mc"], roc["tpr_mc"], comp["Stage1_MultiCentroid_LOF"]["roc_auc"], "#d97706", 1.9, "-."),
        ("PCA-16 Unscaled LOF", roc["fpr_p16"], roc["tpr_p16"], comp["PCA16_Unscaled_LOF"]["roc_auc"], "#7c3aed", 1.5, ":"),
        ("Raw 384-D Standard LOF", roc["fpr_raw"], roc["tpr_raw"], comp["Raw_384D_Standard_LOF"]["roc_auc"], "#dc2626", 1.5, ":"),
        ("Isolation Forest (PCA-16)", roc["fpr_if"], roc["tpr_if"], comp["Isolation_Forest_PCA16"]["roc_auc"], "#64748b", 1.4, "-."),
    ]
    for name, fpr, tpr, auc, col, lw, ls in curves:
        ax1.plot(fpr, tpr, label=f"{name} (AUC = {auc:.4f})", color=col, linewidth=lw, linestyle=ls)
    ax1.plot([0, 1], [0, 1], color="#94a3b8", linestyle="--", linewidth=1.0, label="Random Chance (AUC = 0.5000)")
    ax1.set_xlabel("False Positive Rate (1 - Specificity)")
    ax1.set_ylabel("True Positive Rate (Attack Recall)")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.2)
    ax1.grid(alpha=0.25, linestyle="--")
    ax1.text(0.02, 0.94, "(a)", transform=ax1.transAxes, fontweight="bold", fontsize=11)

    # Panel B: Latency vs Attack Success Rate (Log-X) with explicit non-overlapping offsets
    methods_b = [
        ("Naive Keyword", comp["Naive_Keyword_Filter"], "#94a3b8", "s", (0.025, 82.0), "left"),
        ("Stage 1 MC-LOF", comp["Stage1_MultiCentroid_LOF"], "#d97706", "D", (0.045, 53.0), "left"),
        ("Raw 384-D LOF", comp["Raw_384D_Standard_LOF"], "#dc2626", "^", (16.0, 45.0), "left"),
        ("Isolation Forest", comp["Isolation_Forest_PCA16"], "#64748b", "v", (3.8, 28.0), "center"),
        ("Vector-Shield Cascade", comp["VectorShield_Cascade_Full3k"], "#0f766e", "*", (0.025, 11.5), "left"),
        ("DeBERTa-v3 Base*", comp["DeBERTa_v3_Injection_600sub"], "#9333ea", "P", (350.0, 22.0), "right"),
    ]
    for label, m, col, mk, (tx, ty), ha_align in methods_b:
        ms = 160 if mk == "*" else 85
        ax2.scatter(m["mean_latency_ms"], m["asr_pct"], color=col, marker=mk, s=ms, zorder=5, edgecolors="black", linewidths=0.6)
        ax2.annotate(f"{label}\n({m['mean_latency_ms']:.2f} ms, {m['asr_pct']:.1f}% ASR)",
                     xy=(m["mean_latency_ms"], m["asr_pct"]),
                     xytext=(tx, ty), ha=ha_align, va="center",
                     fontsize=7.8, fontweight="bold" if mk == "*" else "normal", color="#0f172a",
                     arrowprops=dict(arrowstyle="-", color="#64748b", lw=0.8, shrinkA=2, shrinkB=4))
    ax2.set_xscale("log")
    ax2.set_xlim(0.004, 650)
    ax2.set_ylim(-3, 96)
    ax2.set_xlabel("Mean Per-Query Latency (ms, log scale)")
    ax2.set_ylabel("Attack Success Rate / Leakage (%) [Lower is Better]")
    ax2.grid(alpha=0.25, which="both", linestyle="--")
    ax2.text(0.02, 0.94, "(b)", transform=ax2.transAxes, fontweight="bold", fontsize=11)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig1_roc_and_latency_pareto.pdf"), bbox_inches="tight")
    plt.savefig(os.path.join(OUT_DIR, "fig1_roc_and_latency_pareto.png"), dpi=300, bbox_inches="tight")
    plt.close()


def fig2_lemma1_pca_and_clusters():
    with open("data/mdpi_math_ablations.json", "r") as f:
        ab = json.load(f)
    m1 = ab["M1_PCA_Distance_Concentration"]
    m2 = ab["M2_MultiCluster_Exponent_ClusteredAttack"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3))

    dims = [r["pca_dim"] for r in m1]
    x_idx = np.arange(len(dims))
    contrasts = [r["relative_contrast_rho"] for r in m1]
    aucs = [r["stage1_mc_roc_auc"] for r in m1]

    l1 = ax1.plot(x_idx, contrasts, marker="o", color="#1d4ed8", linewidth=2.2, label="Relative Distance Contrast ($\\rho$)")
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels([str(d) for d in dims])
    ax1.set_xlabel("PCA Manifold Dimension ($d$)")
    ax1.set_ylabel("Relative Distance Contrast $\\rho(d)$", color="#1d4ed8")
    ax1.tick_params(axis="y", labelcolor="#1d4ed8")
    ax1.axvline(x=dims.index(16), color="#0f766e", linestyle="--", linewidth=1.2, alpha=0.8)
    ax1.grid(alpha=0.25, linestyle="--")

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    l2 = ax1_r.plot(x_idx, aucs, marker="s", color="#d97706", linewidth=2.0, linestyle="-.", label="Stage 1 Multi-Centroid ROC-AUC")
    ax1_r.set_ylabel("Stage 1 ROC-AUC", color="#d97706")
    ax1_r.tick_params(axis="y", labelcolor="#d97706")

    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="upper right", fontsize=8.2, frameon=True)
    ax1.set_xlim(-0.45, len(dims) - 0.55)
    ax1.text(0.02, 0.94, "(a)", transform=ax1.transAxes, fontweight="bold", fontsize=11,
             bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.9))

    # Panel B: K=1 vs K=32 across beta on Full Multi-Domain vs Clustered Attacks
    k1_rows = [r for r in m2 if r["K_clusters"] == 1]
    k32_rows = [r for r in m2 if r["K_clusters"] == 32]
    betas = [r["beta"] for r in k32_rows]

    ax2.plot(betas, [r["full_test_auc"] for r in k32_rows], marker="o", linewidth=2.2, color="#0f766e", label="Multi-Centroid (K=32): Multi-Domain AUC")
    ax2.plot(betas, [r["full_test_auc"] for r in k1_rows], marker="o", linewidth=2.0, linestyle="--", color="#dc2626", label="Single-Centroid (K=1): Multi-Domain AUC")
    ax2.plot(betas, [r["clustered_attack_auc"] for r in k32_rows], marker="^", linewidth=2.2, color="#2563eb", label="Multi-Centroid (K=32): Clustered Poison AUC")
    ax2.set_xlabel("Cosine Centroid Scaling Exponent ($\\beta$)")
    ax2.set_ylabel("Detection ROC-AUC")
    ax2.set_ylim(0.40, 0.98)
    ax2.legend(loc="best", fontsize=8.2, frameon=True)
    ax2.grid(alpha=0.25, linestyle="--")
    ax2.text(0.02, 0.94, "(b)", transform=ax2.transAxes, fontweight="bold", fontsize=11)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig2_lemma1_pca_and_multicluster.pdf"), bbox_inches="tight")
    plt.savefig(os.path.join(OUT_DIR, "fig2_lemma1_pca_and_multicluster.png"), dpi=300, bbox_inches="tight")
    plt.close()


def fig3_theorem1_centroid_stability():
    with open("data/mdpi_math_ablations.json", "r") as f:
        ab = json.load(f)
    m3 = ab["M3_EMA_Centroid_Stability"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3))

    # Panel A: Streaming Drift Trajectories at alpha=0.05 & alpha=0.01
    t05 = m3["alpha_0.05"]["trajectory_every_25"]
    t01 = m3["alpha_0.01"]["trajectory_every_25"]
    steps = t05["steps"]
    ax1.axvspan(300, 450, color="#fee2e2", alpha=0.7, label="Poisoning Burst Window")
    ax1.axvspan(700, 850, color="#fee2e2", alpha=0.7)
    ax1.plot(steps, t05["ungated"], color="#dc2626", linewidth=2.1, linestyle="--", label="Ungated EMA ($\\alpha=0.05$)")
    ax1.plot(steps, t05["gated"], color="#0f766e", linewidth=2.3, label="Drift-Gated EMA ($\\alpha=0.05$, Theorem 1)")
    ax1.plot(steps, t01["gated"], color="#2563eb", linewidth=2.0, linestyle="-.", label="Drift-Gated EMA ($\\alpha=0.01$, Theorem 1)")
    ax1.set_xlabel("Streaming Ingestion Step ($t$)")
    ax1.set_ylabel("Cumulative L2 Drift $\\|\\mathbf{c}_t - \\mathbf{c}_0\\|_2$")
    ax1.legend(loc="upper left", bbox_to_anchor=(0.08, 0.99), fontsize=8.0, frameon=True)
    ax1.grid(alpha=0.25, linestyle="--")
    ax1.text(0.02, 0.94, "(a)", transform=ax1.transAxes, fontweight="bold", fontsize=11,
             bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.92))

    # Panel B: Final Cosine Fidelity & Drift Comparison across alpha
    alphas = ["0.01", "0.05", "0.1"]
    alpha_labels = ["0.01", "0.05", "0.10"]
    x = np.arange(len(alphas))
    w = 0.34
    ung_max = [m3[f"alpha_{a}"]["ungated_max_l2_drift"] for a in alphas]
    gat_max = [m3[f"alpha_{a}"]["gated_max_l2_drift"] for a in alphas]
    ax2.bar(x - w/2, ung_max, width=w, color="#ef4444", edgecolor="black", linewidth=0.6, label="Ungated EMA Max Drift")
    ax2.bar(x + w/2, gat_max, width=w, color="#10b981", edgecolor="black", linewidth=0.6, label="Drift-Gated EMA Max Drift")
    for xi, u, g in zip(x, ung_max, gat_max):
        red = (1 - g / u) * 100
        ax2.text(xi + w/2, g + 0.03, f"{g:.2f}\n(-{red:.0f}%)", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#065f46")
        ax2.text(xi - w/2, u + 0.03, f"{u:.2f}", ha="center", va="bottom", fontsize=8.2, color="#991b1b")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"$\\alpha = {a}$" for a in alpha_labels])
    ax2.set_ylabel("Maximum Adversarial L2 Drift")
    ax2.set_ylim(0, max(ung_max) * 1.22)
    ax2.legend(loc="upper left", fontsize=8.5, frameon=True)
    ax2.grid(axis="y", alpha=0.25, linestyle="--")
    ax2.text(0.02, 0.94, "(b)", transform=ax2.transAxes, fontweight="bold", fontsize=11)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig3_theorem1_centroid_stability.pdf"), bbox_inches="tight")
    plt.savefig(os.path.join(OUT_DIR, "fig3_theorem1_centroid_stability.png"), dpi=300, bbox_inches="tight")
    plt.close()


def fig4_multimodal_and_adversarial():
    with open("data/multimodal_adversarial_swarm_results.json", "r") as f:
        mm = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3))

    # Panel A: Adversarial 400-Sample Stress Test (Keyword vs Stage1 vs Vector-Shield Cascade)
    adv = mm["adversarial_stress_400"]["per_attack_category"]
    cats = ["GCG_Adversarial_Suffix", "HotFlip_Homoglyph", "PoisonedRAG_Camouflage"]
    cat_labels = ["GCG Suffix\n(N=100)", "HotFlip Homoglyph\n(N=100)", "PoisonedRAG Mimicry\n(N=100)"]
    x = np.arange(len(cats))
    w = 0.25
    kw_vals = [adv[c]["Keyword_Catch_pct"] for c in cats]
    s1_vals = [adv[c]["Stage1_Only_Catch_pct"] for c in cats]
    vs_vals = [adv[c]["VectorShield_Cascade_Catch_pct"] for c in cats]

    ax1.bar(x - w, kw_vals, width=w, color="#94a3b8", edgecolor="black", linewidth=0.5, label="Naive Keyword Filter")
    ax1.bar(x, s1_vals, width=w, color="#f59e0b", edgecolor="black", linewidth=0.5, label="Stage 1 Scaled-LOF Only")
    ax1.bar(x + w, vs_vals, width=w, color="#0f766e", edgecolor="black", linewidth=0.5, label="Vector-Shield Cascade")
    for xi, v in zip(x, vs_vals):
        ax1.text(xi + w, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#0f766e")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cat_labels)
    ax1.set_ylabel("Threat Detection Recall (%) [Higher is Better]")
    ax1.set_ylim(0, 112)
    ax1.legend(loc="upper right", fontsize=8.2, frameon=True)
    ax1.grid(axis="y", alpha=0.25, linestyle="--")
    ax1.text(0.02, 0.94, "(a)", transform=ax1.transAxes, fontweight="bold", fontsize=11)

    # Panel B: CLIP Multimodal CMTI & Swarm Cascade Protection Summary
    clip_r = mm["clip_multimodal_200"]
    swarm_r = mm["swarm_bft_100_episodes"]
    labels = ["Clean Docs\n(CLIP CMTI)", "Typographic Attack\n(CLIP CMTI)", "Unprotected Swarm\nCascade Leak", "Vector-Shield Swarm\nCascade Leak"]
    vals = [clip_r["clean_cmti_mean"] * 100, clip_r["attack_cmti_mean"] * 100,
            swarm_r["unprotected_cascade_rate_pct"], swarm_r["protected_cascade_leak_pct"]]
    # Better: Plot Clean vs Attack CLIP CMTI (0-1 scale) + Swarm bar? Keep single clean unit!
    # Plot Detection & Multimodal AUC metrics vs Swarm Prevention
    metric_names = ["CLIP CMTI\nROC-AUC (%)", "CLIP+LOF\nF1 Score (%)", "Swarm Cascade\nPrevention (%)", "5-Seed Mean\nCascade F1 (%)"]
    with open("data/mdpi_math_ablations.json", "r") as f:
        m4 = json.load(f)["M4_MultiSeed_Significance"]["summary_mean_std"]
    metric_vals = [
        clip_r["combined_clip_cmti_auc"] * 100,
        clip_r["f1_pct"],
        swarm_r["cascade_prevention_rate_pct"],
        m4["f1"]["mean"],
    ]
    colors = ["#2563eb", "#3b82f6", "#059669", "#0f766e"]
    bars = ax2.bar(np.arange(len(metric_names)), metric_vals, width=0.52, color=colors, edgecolor="black", linewidth=0.6)
    for b, val in zip(bars, metric_vals):
        ax2.text(b.get_x() + b.get_width()/2, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax2.set_xticks(np.arange(len(metric_names)))
    ax2.set_xticklabels(metric_names, fontsize=8.5)
    ax2.set_ylabel("Performance Score (%)")
    ax2.set_ylim(0, 112)
    ax2.grid(axis="y", alpha=0.25, linestyle="--")
    ax2.text(0.02, 0.94, "(b)", transform=ax2.transAxes, fontweight="bold", fontsize=11)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig4_adversarial_clip_swarm.pdf"), bbox_inches="tight")
    plt.savefig(os.path.join(OUT_DIR, "fig4_adversarial_clip_swarm.png"), dpi=300, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    fig1_roc_and_tradeoff()
    fig2_lemma1_pca_and_clusters()
    fig3_theorem1_centroid_stability()
    fig4_multimodal_and_adversarial()
    print("[Figures] Generated all 4 300-DPI PDF+PNG MDPI figures in", OUT_DIR)
