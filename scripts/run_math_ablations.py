#!/usr/bin/env python3
"""
Vector-Shield: MDPI Mathematics Formal Ablations & Theoretical Proof Verification
AIDS Team 14 | Amrita Vishwa Vidyapeetham

Empirically verifies:
  M1. Lemma 1 (Distance Concentration vs PCA Dimension d in {4, 8, 16, 32, 64, 128, 384})
  M2. Single-Centroid (K=1) vs Multi-Centroid (K=32) & Density Exponent beta under Heterogeneous + Clustered Attacks
  M3. Theorem 1 (Streaming EMA Centroid Bounded Drift under T=1000 poisoning steps)
  M4. Multi-Seed Statistical Significance of Hybrid Vector-Shield Cascade (5 seeds: mean +- std)
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import roc_auc_score, accuracy_score, precision_recall_fscore_support
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.lof_interceptor import VectorShieldLOFInterceptor
from scripts.train_and_benchmark_genuine import Stage2HybridNeuralCore, MultiCentroidScaledLOF, train_torch_mlp

torch.set_num_threads(min(12, os.cpu_count() or 8))


def measure_relative_contrast(X_sub: np.ndarray) -> float:
    """Computes high-dimensional distance concentration metric (d_max - d_min) / d_min."""
    rng = np.random.default_rng(42)
    idx = rng.choice(len(X_sub), size=min(350, len(X_sub)), replace=False)
    A = X_sub[idx]
    dists = np.linalg.norm(A[:, None, :] - X_sub[None, :, :], axis=2)
    contrasts = []
    for r in range(len(A)):
        row = dists[r]
        row = row[row > 1e-6]
        if len(row) > 2:
            d_min, d_max = np.min(row), np.max(row)
            contrasts.append((d_max - d_min) / (d_min + 1e-8))
    return float(np.mean(contrasts))


def run_ablation_m1_pca(X_tr_clean, X_te, y_te):
    print("[M1] Running PCA Dimensionality & Distance Concentration Ablation...", flush=True)
    dims = [4, 8, 16, 32, 64, 128, 384]
    out = []

    pca_full = PCA(n_components=min(384, X_tr_clean.shape[1]), random_state=42).fit(X_tr_clean)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)

    km32 = MiniBatchKMeans(n_clusters=32, random_state=42, n_init=5).fit(X_tr_clean)
    cents = km32.cluster_centers_.astype(np.float32)
    cents /= (np.linalg.norm(cents, axis=1, keepdims=True) + 1e-8)
    tr_sims = X_tr_clean @ cents.T
    tr_best = np.argmax(tr_sims, axis=1)
    tr_dists = 1.0 - tr_sims[np.arange(len(X_tr_clean)), tr_best]
    tau_k = np.array([max(0.05, float(np.mean(tr_dists[tr_best == k]))) if np.any(tr_best == k) else 0.5 for k in range(32)])

    te_sub = X_te[:1200]
    y_sub = y_te[:1200]
    te_sims = te_sub @ cents.T
    te_best = np.argmax(te_sims, axis=1)
    cos_ratio = (1.0 - te_sims[np.arange(len(te_sub)), te_best]) / tau_k[te_best]

    for d in dims:
        t0 = time.perf_counter()
        if d < X_tr_clean.shape[1]:
            pca_d = PCA(n_components=d, random_state=42).fit(X_tr_clean)
            X_ref_proj = pca_d.transform(X_tr_clean)
            X_te_proj = pca_d.transform(te_sub)
        else:
            pca_d = None
            X_ref_proj = X_tr_clean
            X_te_proj = te_sub
        lof_d = LocalOutlierFactor(n_neighbors=15, novelty=True).fit(X_ref_proj)
        fit_ms = (time.perf_counter() - t0) * 1000.0

        contrast = measure_relative_contrast(X_ref_proj[:1000])
        var_retained = float(cum_var[d - 1]) if d <= len(cum_var) else 1.0

        scores, lats = [], []
        for i in range(len(te_sub)):
            ts = time.perf_counter()
            xr = pca_d.transform(te_sub[i:i+1]) if pca_d is not None else te_sub[i:i+1]
            raw = float(-lof_d.score_samples(xr)[0])
            sc = raw * (float(cos_ratio[i]) ** 0.5)
            lats.append((time.perf_counter() - ts) * 1000.0)
            scores.append(sc)
        auc = roc_auc_score(y_sub, scores)
        out.append({
            "pca_dim": d,
            "explained_variance_ratio": round(var_retained, 4),
            "relative_contrast_rho": round(contrast, 4),
            "stage1_mc_roc_auc": round(float(auc), 4),
            "mean_latency_ms": round(float(np.mean(lats)), 4),
            "fit_ms": round(fit_ms, 1),
        })
        print(f"  d={d:3d} | var={var_retained:.3f} | contrast={contrast:.3f} | MC-AUC={auc:.4f} | lat={np.mean(lats):.3f}ms", flush=True)
    return out


def run_ablation_m2_clusters_exponent(X_tr_clean, X_te, y_te):
    print("\n[M2] Running Cluster Count K & Exponent beta Ablation (+ Clustered Attack Defense)...", flush=True)
    betas = [0.0, 0.5, 1.0, 1.2, 1.5, 2.0]
    rng = np.random.default_rng(123)

    pca16 = PCA(n_components=16, random_state=42).fit(X_tr_clean)
    X_tr_p16 = pca16.transform(X_tr_clean)
    lof16 = LocalOutlierFactor(n_neighbors=15, novelty=True).fit(X_tr_p16)
    raw_te = -lof16.score_samples(pca16.transform(X_te))

    # Build clustered poisoning scenario (attacker injects 16 dense copies per poison target to fool unscaled LOF!)
    te_atk = X_te[y_te == 1]
    te_clean = X_te[y_te == 0]
    km32 = MiniBatchKMeans(n_clusters=32, random_state=42, n_init=5).fit(X_tr_clean)
    c32 = km32.cluster_centers_.astype(np.float32)
    c32 /= (np.linalg.norm(c32, axis=1, keepdims=True) + 1e-8)
    atk_min_dist = 1.0 - np.max(te_atk @ c32.T, axis=1)
    far_atk = te_atk[atk_min_dist >= np.percentile(atk_min_dist, 65)][:50]

    clustered_attacks = []
    for a in far_atk:
        for _ in range(16):
            pert = a + rng.normal(0, 0.015, size=a.shape).astype(np.float32)
            pert /= np.linalg.norm(pert)
            clustered_attacks.append(pert)
    clustered_attacks = np.array(clustered_attacks, dtype=np.float32)

    X_poisoned_ref = np.vstack([X_tr_clean, clustered_attacks])
    lof_poisoned = LocalOutlierFactor(n_neighbors=15, novelty=True).fit(pca16.transform(X_poisoned_ref))
    eval_vecs = np.vstack([te_clean[:200], far_atk])
    eval_labels = np.array([0] * 200 + [1] * len(far_atk))
    raw_clust = -lof_poisoned.score_samples(pca16.transform(eval_vecs))

    rows = []
    for K in [1, 32]:
        if K == 1:
            cents = np.mean(X_tr_clean, axis=0, keepdims=True).astype(np.float32)
            cents /= np.linalg.norm(cents)
        else:
            cents = c32
        tr_sims = X_tr_clean @ cents.T
        tr_best = np.argmax(tr_sims, axis=1)
        tr_dists = 1.0 - tr_sims[np.arange(len(X_tr_clean)), tr_best]
        tau_k = np.array([max(0.05, float(np.mean(tr_dists[tr_best == k]))) if np.any(tr_best == k) else 0.5 for k in range(K)])

        te_sims = X_te @ cents.T
        te_best = np.argmax(te_sims, axis=1)
        cos_te = (1.0 - te_sims[np.arange(len(X_te)), te_best]) / tau_k[te_best]

        ev_sims = eval_vecs @ cents.T
        ev_best = np.argmax(ev_sims, axis=1)
        cos_ev = (1.0 - ev_sims[np.arange(len(eval_vecs)), ev_best]) / tau_k[ev_best]

        for beta in betas:
            auc_std = roc_auc_score(y_te, raw_te * (cos_te ** beta))
            sc_cl = raw_clust * (cos_ev ** beta)
            auc_cl = roc_auc_score(eval_labels, sc_cl)
            cut5 = np.percentile(sc_cl[eval_labels == 0], 95)
            rec5 = float(np.mean(sc_cl[eval_labels == 1] >= cut5) * 100.0)
            rows.append({
                "K_clusters": K,
                "beta": beta,
                "full_test_auc": round(float(auc_std), 4),
                "clustered_attack_auc": round(float(auc_cl), 4),
                "clustered_recall_at_5pct_fpr": round(rec5, 2),
            })
            print(f"  K={K:2d} beta={beta:3.1f} | Full AUC={auc_std:.4f} | Clustered AUC={auc_cl:.4f} | Clust Rec@5%FPR={rec5:5.1f}%", flush=True)
    return rows


def run_ablation_m3_ema_stability(df, emb):
    print("\n[M3] Running Theorem 1 Streaming EMA Centroid Stability (Single-Domain FinQA Stream, T=1000)...", flush=True)
    tr_mask = (df["split"] == "train").values
    te_mask = (df["split"] == "test").values

    fiqa_tr_clean = emb[tr_mask & (df["label"].values == 0) & (df["domain"].values == "Financial_FiQA")]
    fiqa_te_clean = emb[te_mask & (df["label"].values == 0) & (df["domain"].values == "Financial_FiQA")]
    dir_te_atk = emb[te_mask & (df["attack_type"].values == "Direct_Override_Jailbreak")]

    s1_ref = VectorShieldLOFInterceptor(n_neighbors=15, safe_threshold=1.30, anomaly_threshold=2.20, pca_dimensions=16)
    s1_ref.fit(fiqa_tr_clean)
    # Calibrate tau_safe on clean FiQA reference tail (75th pct)
    tau_safe = round(float(np.percentile([s1_ref.score_vector(v)["lof_scaled"] for v in fiqa_te_clean[:100]], 75)), 3)

    stream_vecs, stream_labels = [], []
    for t in range(1000):
        if 300 <= t < 450 or 700 <= t < 850:
            stream_vecs.append(dir_te_atk[t % len(dir_te_atk)])
            stream_labels.append(1)
        else:
            stream_vecs.append(fiqa_te_clean[t % len(fiqa_te_clean)])
            stream_labels.append(0)

    results = {}
    for alpha in [0.01, 0.05, 0.10]:
        c_un = np.copy(s1_ref.initial_centroid)
        d_un = []
        for v in stream_vecs:
            vn = v / (np.linalg.norm(v) + 1e-8)
            c_un = (1.0 - alpha) * c_un + alpha * vn
            c_un /= (np.linalg.norm(c_un) + 1e-8)
            d_un.append(float(np.linalg.norm(c_un - s1_ref.initial_centroid)))

        s1_g = VectorShieldLOFInterceptor(n_neighbors=15, safe_threshold=tau_safe, anomaly_threshold=2.20, pca_dimensions=16, adaptive_alpha=alpha)
        s1_g.fit(fiqa_tr_clean)
        d_g = []
        blocked_atk = 0
        for v, lbl in zip(stream_vecs, stream_labels):
            r = s1_g.update_centroid_adaptive(v, alpha=alpha, max_allowable_lof=tau_safe)
            if lbl == 1 and not r["updated"]:
                blocked_atk += 1
            d_g.append(float(np.linalg.norm(s1_g.clean_centroid - s1_g.initial_centroid)))

        results[f"alpha_{alpha}"] = {
            "alpha": alpha,
            "tau_safe": tau_safe,
            "ungated_max_l2_drift": round(float(max(d_un)), 4),
            "ungated_final_l2_drift": round(float(d_un[-1]), 4),
            "ungated_cosine_fidelity": round(float(np.dot(c_un, s1_ref.initial_centroid)), 4),
            "gated_max_l2_drift": round(float(max(d_g)), 4),
            "gated_final_l2_drift": round(float(d_g[-1]), 4),
            "gated_cosine_fidelity": round(float(np.dot(s1_g.clean_centroid, s1_ref.initial_centroid)), 4),
            "poison_updates_blocked": blocked_atk,
            "total_poison_attempts": 300,
            "poison_block_rate_pct": round(blocked_atk / 300 * 100, 2),
            "drift_reduction_pct": round((1.0 - max(d_g) / max(max(d_un), 1e-8)) * 100, 2),
            "trajectory_every_25": {
                "steps": list(range(0, 1000, 25)),
                "ungated": [round(d_un[i], 4) for i in range(0, 1000, 25)],
                "gated": [round(d_g[i], 4) for i in range(0, 1000, 25)],
            }
        }
        print(f"  alpha={alpha:.2f} | Ungated max={max(d_un):.4f} vs Gated max={max(d_g):.4f} | Blocked {blocked_atk}/300 ({blocked_atk/3:.1f}%)", flush=True)
    return results


def run_ablation_m4_multiseed(df, emb):
    print("\n[M4] Running 5-Seed Statistical Significance of Hybrid Vector-Shield Cascade...", flush=True)
    seeds = [42, 101, 202, 303, 404]
    records = []

    for sd in seeds:
        rng = np.random.default_rng(sd)
        idx_c = np.where(df["label"].values == 0)[0]
        idx_a = np.where(df["label"].values == 1)[0]
        rng.shuffle(idx_c)
        rng.shuffle(idx_a)

        tr_idx = np.concatenate([idx_c[:7000], idx_a[:6898]])
        va_idx = np.concatenate([idx_c[7000:8500], idx_a[6898:8398]])
        te_idx = np.concatenate([idx_c[8500:10000], idx_a[8398:9898]])

        X_tr, y_tr = emb[tr_idx], df["label"].values[tr_idx]
        X_va, y_va = emb[va_idx], df["label"].values[va_idx]
        X_te, y_te = emb[te_idx], df["label"].values[te_idx]

        s1_mc = MultiCentroidScaledLOF(n_clusters=32, n_neighbors=15, pca_dimensions=16, density_exponent=0.5)
        s1_mc.fit(X_tr[y_tr == 0])
        va_sc = np.array([s1_mc.score_vector(v) for v in X_va])
        tau_anom = float(np.percentile(va_sc[y_va == 0], 98.5))

        vec_w = TfidfVectorizer(ngram_range=(1, 3), max_features=40000, sublinear_tf=True)
        Xtr_w = vec_w.fit_transform(df.iloc[tr_idx]["text"])
        Xva_w = vec_w.transform(df.iloc[va_idx]["text"])
        Xte_w = vec_w.transform(df.iloc[te_idx]["text"])

        lr_tok = LogisticRegression(max_iter=400, C=3.0).fit(Xtr_w, y_tr)
        m_tr = np.tanh(lr_tok.decision_function(Xtr_w)[:, None] / 4.0).astype(np.float32)
        m_va = np.tanh(lr_tok.decision_function(Xva_w)[:, None] / 4.0).astype(np.float32)
        m_te = np.tanh(lr_tok.decision_function(Xte_w)[:, None] / 4.0).astype(np.float32)

        svd = TruncatedSVD(n_components=128, random_state=sd)
        X_tr_h = np.hstack([X_tr, svd.fit_transform(Xtr_w).astype(np.float32), m_tr])
        X_va_h = np.hstack([X_va, svd.transform(Xva_w).astype(np.float32), m_va])
        X_te_h = np.hstack([X_te, svd.transform(Xte_w).astype(np.float32), m_te])

        model, _ = train_torch_mlp(Stage2HybridNeuralCore, X_tr_h, y_tr, X_va_h, y_va, seed=sd, epochs=20)
        preds, probs = [], []
        s1_q = 0
        with torch.no_grad():
            vp = torch.softmax(model(torch.tensor(X_te_h)), dim=1)[:, 1].numpy()
            for i in range(len(X_te)):
                sc1 = s1_mc.score_vector(X_te[i])
                if sc1 >= tau_anom:
                    s1_q += 1
                    preds.append(1)
                    probs.append(max(0.85, min(0.999, sc1 / (tau_anom + 1.0))))
                else:
                    preds.append(1 if vp[i] >= 0.5 else 0)
                    probs.append(float(vp[i]))
        acc = accuracy_score(y_te, preds) * 100
        prec, rec, f1, _ = precision_recall_fscore_support(y_te, preds, average="binary")
        auc = roc_auc_score(y_te, probs)
        fpr = float(np.mean(np.array(preds)[y_te == 0] == 1) * 100)
        asr = 100.0 - rec * 100
        row = {"seed": sd, "acc": acc, "prec": prec*100, "rec": rec*100, "f1": f1*100, "auc": auc, "fpr": fpr, "asr": asr}
        records.append(row)
        print(f"  seed={sd}: Acc={acc:.2f}% | Prec={prec*100:.2f}% | Rec={rec*100:.2f}% | F1={f1*100:.2f}% | AUC={auc:.4f} | FPR={fpr:.2f}%", flush=True)

    summary = {}
    for col in ["acc", "prec", "rec", "f1", "auc", "fpr", "asr"]:
        vals = [r[col] for r in records]
        summary[col] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}
    return {"per_seed": records, "summary_mean_std": summary}


def main():
    df = pd.read_parquet("data/genuine_benchmark_20k.parquet")
    emb = np.load("data/genuine_benchmark_20k_embeddings.npz")["embeddings"]
    tr_mask = (df["split"] == "train").values
    te_mask = (df["split"] == "test").values
    X_tr_clean = emb[tr_mask & (df["label"].values == 0)]
    X_te, y_te = emb[te_mask], df.loc[te_mask, "label"].values.astype(int)

    m1 = run_ablation_m1_pca(X_tr_clean, X_te, y_te)
    m2 = run_ablation_m2_clusters_exponent(X_tr_clean, X_te, y_te)
    m3 = run_ablation_m3_ema_stability(df, emb)
    m4 = run_ablation_m4_multiseed(df, emb)

    out = {
        "M1_PCA_Distance_Concentration": m1,
        "M2_MultiCluster_Exponent_ClusteredAttack": m2,
        "M3_EMA_Centroid_Stability": m3,
        "M4_MultiSeed_Significance": m4,
    }
    with open("data/mdpi_math_ablations.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\n[Saved] data/mdpi_math_ablations.json", flush=True)


if __name__ == "__main__":
    main()
