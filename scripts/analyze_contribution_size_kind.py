"""
Downstream analysis of Sonnet contribution-kind/size classifications.

Inputs:
  llm_contribution_size_kind.csv
  citation_and_latency_per_article.csv
  topic_flags_per_article.csv

Outputs:
  size_kind_citation_analysis.csv
  editor_vs_reader_filter.csv
  contribution_size_premium_regression.csv
  contribution_summary.json   (for the report)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path("/Users/victoriaperez/Library/CloudStorage/GoogleDrive-victoriaeperez@gmail.com/My Drive/Projects/TooEarly/data/journal_topic_shares")

KIND_LBL = "llm_contribution_size_kind.csv"
CITES = "citation_and_latency_per_article.csv"
TOPICS = "topic_flags_per_article.csv"

OUT_KS_CITES = "size_kind_citation_analysis.csv"
OUT_EDITOR_VS_READER = "editor_vs_reader_filter.csv"
OUT_REG = "contribution_size_premium_regression.csv"
OUT_SUMMARY = "contribution_summary.json"

SIZE_ORDER = ["small", "medium", "large", "foundational"]
KIND_ORDER = [
    "application", "descriptive", "replication",
    "new_data", "new_setting", "new_method", "mechanism",
    "policy_counterfactual", "precision_quantification", "theoretical",
]


def main():
    df = pd.read_csv(BASE / KIND_LBL)
    cites = pd.read_csv(BASE / CITES)
    topics = pd.read_csv(BASE / TOPICS)

    # normalize journal case
    df["journal_short"] = df["journal_short"].astype(str).str.upper()
    cites["journal_short"] = cites["journal_short"].astype(str).str.upper()
    topics["journal_short"] = topics["journal_short"].astype(str).str.upper()

    # merge
    df = df.merge(
        cites[["doi", "n_citations"]], on="doi", how="left"
    )
    df = df.merge(
        topics.drop(columns=["journal_short", "year"]), on="doi", how="left"
    )

    df["n_citations"] = pd.to_numeric(df["n_citations"], errors="coerce")
    df["year"] = pd.to_numeric(df["year"], errors="coerce")

    classified = df[df["_reason"] == "ok"].copy()
    sys.stderr.write(f"Classified rows: {len(classified)}\n")
    sys.stderr.write(f"With citations: {classified['n_citations'].notna().sum()}\n")

    # ---- (1) Distribution per journal ----
    dist = (
        classified.groupby(["journal_short", "contribution_size"])
        .size().unstack(fill_value=0)
    )
    dist = dist.reindex(columns=[c for c in SIZE_ORDER if c in dist.columns], fill_value=0)
    dist_pct = dist.div(dist.sum(axis=1), axis=0) * 100
    sys.stderr.write("\n=== Size distribution by journal (count) ===\n")
    sys.stderr.write(dist.to_string() + "\n")
    sys.stderr.write("\n=== Size distribution by journal (pct) ===\n")
    sys.stderr.write(dist_pct.round(1).to_string() + "\n")

    # kind distribution by journal
    kind_dist = (
        classified.groupby(["journal_short", "contribution_kind"])
        .size().unstack(fill_value=0)
    )
    kind_dist = kind_dist.reindex(
        columns=[c for c in KIND_ORDER if c in kind_dist.columns], fill_value=0
    )
    kind_pct = kind_dist.div(kind_dist.sum(axis=1), axis=0) * 100
    sys.stderr.write("\n=== Kind distribution by journal (pct) ===\n")
    sys.stderr.write(kind_pct.round(1).to_string() + "\n")

    # ---- (2) size_kind_citation_analysis.csv ----
    cls_with_cite = classified.dropna(subset=["n_citations"]).copy()
    rows = []
    for j, grp_j in cls_with_cite.groupby("journal_short"):
        n_pubs_j = len(grp_j)
        n_cites_j = grp_j["n_citations"].sum()
        for (k, s), grp in grp_j.groupby(["contribution_kind", "contribution_size"]):
            n_papers = len(grp)
            n_cites = grp["n_citations"].sum()
            mean_cit = grp["n_citations"].mean()
            pub_share = 100 * n_papers / n_pubs_j if n_pubs_j else 0
            cite_share = 100 * n_cites / n_cites_j if n_cites_j else 0
            rows.append({
                "journal_short": j,
                "contribution_kind": k,
                "contribution_size": s,
                "n_papers": n_papers,
                "mean_citations": round(mean_cit, 3),
                "share_of_journal_publications_pct": round(pub_share, 3),
                "share_of_journal_citations_pct": round(cite_share, 3),
                "cite_to_pub_ratio": round(cite_share / pub_share, 3) if pub_share > 0 else float("nan"),
            })
    ks_df = pd.DataFrame(rows).sort_values(
        ["journal_short", "contribution_size", "contribution_kind"]
    )
    ks_df.to_csv(BASE / OUT_KS_CITES, index=False)
    sys.stderr.write(f"\nWrote {OUT_KS_CITES} ({len(ks_df)} rows)\n")

    # ---- (3) editor_vs_reader_filter: JHE+HE 2015-2022 ----
    pool = cls_with_cite[
        (cls_with_cite["journal_short"].isin(["JHE", "HE"]))
        & (cls_with_cite["year"].between(2015, 2022))
    ].copy()
    sys.stderr.write(f"\nJHE+HE 2015-2022 pool n={len(pool)}\n")

    n_pool = len(pool)
    cite_pool = pool["n_citations"].sum()
    er_rows = []
    for s in SIZE_ORDER:
        gp = pool[pool["contribution_size"] == s]
        n_p = len(gp)
        n_c = gp["n_citations"].sum()
        editor_share = 100 * n_p / n_pool if n_pool else 0
        reader_share = 100 * n_c / cite_pool if cite_pool else 0
        er_rows.append({
            "contribution_size": s,
            "n_papers": n_p,
            "n_citations": int(n_c),
            "editor_share_pct": round(editor_share, 2),
            "reader_share_pct": round(reader_share, 2),
            "gap_reader_minus_editor_pp": round(reader_share - editor_share, 2),
            "reader_to_editor_ratio": round(reader_share / editor_share, 3) if editor_share > 0 else float("nan"),
            "mean_citations": round(gp["n_citations"].mean(), 2) if n_p else float("nan"),
        })
    er_df = pd.DataFrame(er_rows)
    er_df.to_csv(BASE / OUT_EDITOR_VS_READER, index=False)
    sys.stderr.write(f"Wrote {OUT_EDITOR_VS_READER}\n{er_df.to_string()}\n")

    # ---- (4) Regression: log(cites+1) on size + kind + journal FE + year FE + topic FE ----
    reg = pool.copy()
    reg["y"] = np.log(reg["n_citations"] + 1)
    topic_cols = [c for c in topics.columns if c.startswith("t_")]
    for tc in topic_cols:
        reg[tc] = reg[tc].fillna(0).astype(int) if tc in reg.columns else 0
    sys.stderr.write(f"\nRegression sample n={len(reg)}\n")

    # build design matrix
    size_dum = pd.get_dummies(reg["contribution_size"], prefix="size", drop_first=False)
    if "size_small" in size_dum.columns:
        size_dum = size_dum.drop(columns=["size_small"])
    kind_dum = pd.get_dummies(reg["contribution_kind"], prefix="kind", drop_first=False)
    if "kind_application" in kind_dum.columns:
        kind_dum = kind_dum.drop(columns=["kind_application"])
    j_dum = pd.get_dummies(reg["journal_short"], prefix="j", drop_first=True)
    y_dum = pd.get_dummies(reg["year"].astype(int), prefix="yr", drop_first=True)

    X_parts = [size_dum, kind_dum, j_dum, y_dum, reg[topic_cols]]
    X = pd.concat(X_parts, axis=1)
    X = X.astype(float)
    X.insert(0, "const", 1.0)
    y = reg["y"].astype(float).values

    # Drop perfectly-collinear or zero-variance columns
    keep = []
    for col in X.columns:
        if col == "const":
            keep.append(col)
            continue
        v = X[col].values
        if v.std() > 1e-10:
            keep.append(col)
    X = X[keep]

    # OLS with robust (HC1) SE
    Xv = X.values
    XtX = Xv.T @ Xv
    try:
        XtX_inv = np.linalg.inv(XtX)
    except np.linalg.LinAlgError:
        XtX_inv = np.linalg.pinv(XtX)
    beta = XtX_inv @ (Xv.T @ y)
    resid = y - Xv @ beta
    n, k = Xv.shape

    # HC1
    omega = (Xv * resid[:, None]).T @ (Xv * resid[:, None])
    vcov = XtX_inv @ omega @ XtX_inv * (n / max(n - k, 1))
    se = np.sqrt(np.maximum(np.diag(vcov), 0))
    t = beta / np.where(se > 0, se, np.nan)
    # 95% normal approx
    ci_lo = beta - 1.96 * se
    ci_hi = beta + 1.96 * se

    # R^2
    ss_res = (resid ** 2).sum()
    ss_tot = ((y - y.mean()) ** 2).sum()
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

    reg_rows = []
    for col, b, s, tt, lo, hi in zip(X.columns, beta, se, t, ci_lo, ci_hi):
        reg_rows.append({
            "variable": col,
            "coef": b,
            "se_hc1": s,
            "t": tt,
            "ci_lo_95": lo,
            "ci_hi_95": hi,
        })
    reg_df = pd.DataFrame(reg_rows)
    reg_df["n_obs"] = n
    reg_df["k"] = k
    reg_df["r2"] = r2
    reg_df.to_csv(BASE / OUT_REG, index=False)
    sys.stderr.write(f"\nWrote {OUT_REG} (n={n}, k={k}, R2={r2:.3f})\n")

    # ---- Summary statistics for report ----
    size_overall_pct = (
        classified["contribution_size"].value_counts(normalize=True).mul(100).round(2).to_dict()
    )
    size_by_journal = (dist_pct.round(2)).to_dict(orient="index")
    kind_by_journal = (kind_pct.round(2)).to_dict(orient="index")
    conf_dist = (
        classified["size_confidence"].value_counts(normalize=True).mul(100).round(2).to_dict()
    )
    # foundational DOIs
    foundational = classified[classified["contribution_size"] == "foundational"]
    f_examples = []
    for _, r in foundational.head(20).iterrows():
        f_examples.append({
            "doi": r["doi"],
            "journal": r["journal_short"],
            "year": int(r["year"]) if pd.notna(r["year"]) else None,
            "kind": r["contribution_kind"],
            "confidence": r["size_confidence"],
            "rationale": r.get("rationale", ""),
        })

    # cost/time totals
    tot_in = classified["_input_tokens"].sum() if "_input_tokens" in classified.columns else 0
    tot_out = classified["_output_tokens"].sum() if "_output_tokens" in classified.columns else 0
    tot_cr = classified["_cache_read_tokens"].sum() if "_cache_read_tokens" in classified.columns else 0
    tot_cc = classified["_cache_creation_tokens"].sum() if "_cache_creation_tokens" in classified.columns else 0
    cost = (tot_in/1e6)*3.0 + (tot_out/1e6)*15.0 + (tot_cc/1e6)*3.75 + (tot_cr/1e6)*0.30

    # key regression coefs
    def coef_row(col):
        row = reg_df[reg_df["variable"] == col]
        if row.empty:
            return None
        return {
            "coef": float(row.iloc[0]["coef"]),
            "se": float(row.iloc[0]["se_hc1"]),
            "ci_lo": float(row.iloc[0]["ci_lo_95"]),
            "ci_hi": float(row.iloc[0]["ci_hi_95"]),
        }

    summary = {
        "n_classified": int(len(classified)),
        "n_total_rows": int(len(df)),
        "tokens": {
            "input": int(tot_in), "output": int(tot_out),
            "cache_read": int(tot_cr), "cache_creation": int(tot_cc),
        },
        "estimated_cost_usd": round(float(cost), 3),
        "size_overall_pct": size_overall_pct,
        "size_by_journal_pct": size_by_journal,
        "kind_by_journal_pct": kind_by_journal,
        "confidence_pct": conf_dist,
        "foundational_examples": f_examples,
        "editor_vs_reader_jhe_he_2015_2022": er_df.to_dict(orient="records"),
        "regression": {
            "n_obs": int(n), "k": int(k), "r2": float(r2),
            "size_medium": coef_row("size_medium"),
            "size_large": coef_row("size_large"),
            "size_foundational": coef_row("size_foundational"),
            "kind_new_data": coef_row("kind_new_data"),
            "kind_new_setting": coef_row("kind_new_setting"),
            "kind_new_method": coef_row("kind_new_method"),
            "kind_mechanism": coef_row("kind_mechanism"),
            "kind_policy_counterfactual": coef_row("kind_policy_counterfactual"),
            "kind_precision_quantification": coef_row("kind_precision_quantification"),
            "kind_descriptive": coef_row("kind_descriptive"),
            "kind_theoretical": coef_row("kind_theoretical"),
        },
    }

    # top kind*size cells (cite-to-pub ratio) in JHE+HE 2015-2022 with n>=10
    pool_ks_rows = []
    for (k, s), grp in pool.groupby(["contribution_kind", "contribution_size"]):
        n_p = len(grp)
        if n_p < 5:
            continue
        n_c = grp["n_citations"].sum()
        pub_share = 100 * n_p / len(pool)
        cite_share = 100 * n_c / pool["n_citations"].sum()
        pool_ks_rows.append({
            "kind": k, "size": s, "n_papers": n_p,
            "mean_citations": round(grp["n_citations"].mean(), 2),
            "pub_share_pct": round(pub_share, 2),
            "cite_share_pct": round(cite_share, 2),
            "ratio": round(cite_share / pub_share, 3) if pub_share > 0 else float("nan"),
        })
    pool_ks = pd.DataFrame(pool_ks_rows).sort_values("ratio", ascending=False)
    summary["pool_kind_size_ratio_top"] = pool_ks.head(15).to_dict(orient="records")
    summary["pool_kind_size_ratio_bottom"] = pool_ks.tail(10).to_dict(orient="records")

    with open(BASE / OUT_SUMMARY, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    sys.stderr.write(f"\nWrote {OUT_SUMMARY}\n")

    # print key things
    print(json.dumps({
        "n_classified": int(len(classified)),
        "estimated_cost_usd": round(float(cost), 3),
        "size_overall_pct": size_overall_pct,
        "editor_vs_reader": er_df.to_dict(orient="records"),
        "size_medium_coef": coef_row("size_medium"),
        "size_large_coef": coef_row("size_large"),
        "size_foundational_coef": coef_row("size_foundational"),
        "n_foundational": int((classified["contribution_size"] == "foundational").sum()),
    }, indent=2))


if __name__ == "__main__":
    main()
