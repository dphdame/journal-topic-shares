"""
After llm_size_of_finding_per_article.csv exists, this script:
  1. Joins LLM and regex labels by DOI.
  2. Computes per-category comparison: n_regex, n_llm, n_both, n_regex_only,
     n_llm_only, Cohen's kappa, agreement rate.
  3. Runs OLS log(cites+1) on mechanism with 4 specs (no controls, +journal FE,
     +year FE, +topic FE), restricted to 2015-2022 JHE+HE.
  4. Also runs lift_intensity continuous, and primary_lift==mechanism exclusive.
  5. Writes:
        llm_size_of_finding_per_article.csv  (LLM labels + regex labels joined)
        llm_vs_regex_comparison.csv
        llm_mechanism_premium.csv
        llm_examples_disagreement.csv
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path("/Users/victoriaperez/Library/CloudStorage/GoogleDrive-victoriaeperez@gmail.com/My Drive/Projects/TooEarly/data/journal_topic_shares")

CATEGORIES = [
    "new_data",
    "new_setting",
    "new_method",
    "mechanism",
    "policy_counterfactual",
    "precision_quantification",
]


def cohens_kappa(a, b):
    """Return Cohen's kappa for two binary arrays."""
    a = np.asarray(a).astype(int)
    b = np.asarray(b).astype(int)
    n = len(a)
    if n == 0:
        return float("nan")
    po = (a == b).mean()
    pa = a.mean()
    pb = b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    if pe >= 1.0:
        return float("nan")
    return (po - pe) / (1 - pe)


def compute_comparison(llm_df, regex_df):
    """Per-category comparison metrics."""
    m = llm_df.merge(regex_df, on="doi", suffixes=("_llm", "_regex"))
    rows = []
    for cat in CATEGORIES:
        llm = m[f"{cat}_llm"].astype(int)
        reg = m[f"{cat}_regex"].astype(int)
        n_llm = int(llm.sum())
        n_regex = int(reg.sum())
        n_both = int(((llm == 1) & (reg == 1)).sum())
        n_regex_only = int(((reg == 1) & (llm == 0)).sum())
        n_llm_only = int(((reg == 0) & (llm == 1)).sum())
        kappa = cohens_kappa(llm, reg)
        agreement = float((llm == reg).mean())
        ratio = (n_llm / n_regex) if n_regex > 0 else float("nan")
        rows.append({
            "category": cat,
            "n_regex": n_regex,
            "n_llm": n_llm,
            "n_both": n_both,
            "n_regex_only": n_regex_only,
            "n_llm_only": n_llm_only,
            "ratio_llm_to_regex": round(ratio, 3),
            "cohens_kappa": round(kappa, 3),
            "agreement_rate": round(agreement, 4),
            "n_compared": len(m),
        })
    return pd.DataFrame(rows)


def ols_robust(y, X):
    """OLS with HC1 robust SE. Returns dict with coef vec, se vec, r2, n."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)
    n, k = X.shape
    # solve OLS
    XtX = X.T @ X
    XtX_inv = np.linalg.pinv(XtX)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    rss = (resid ** 2).sum()
    tss = ((y - y.mean()) ** 2).sum()
    r2 = 1 - rss / tss if tss > 0 else float("nan")
    # HC1 robust SE
    u = resid.reshape(-1, 1)
    omega = X * (u ** 2)
    meat = X.T @ (X * (u ** 2))
    vcov = XtX_inv @ meat @ XtX_inv
    # small-sample correction
    dof = max(n - k, 1)
    vcov *= n / dof
    se = np.sqrt(np.maximum(np.diag(vcov), 0.0))
    return {
        "beta": beta,
        "se": se,
        "n": n,
        "k": k,
        "r2": r2,
    }


def build_design(df, focal_vars, controls):
    """Build design matrix with intercept + focal_vars + controls (FE dummies)."""
    cols = ["_intercept"] + list(focal_vars) + list(controls)
    X = np.column_stack([np.ones(len(df))] + [df[c].values for c in focal_vars + controls])
    return X, cols


def add_dummies(df, col, drop_first=True):
    """Return dummy column names added to df (in place)."""
    levels = sorted(df[col].dropna().unique().tolist())
    if drop_first:
        levels = levels[1:]
    new_cols = []
    for lev in levels:
        name = f"{col}__{lev}"
        df[name] = (df[col] == lev).astype(int)
        new_cols.append(name)
    return new_cols


def run_specs(df, focal_var, label, topic_cols):
    """Run 4 specs: no controls / +journal FE / +year FE / +topic FE."""
    df = df.copy()
    df["log_cites"] = np.log(df["n_citations"].fillna(0).astype(float) + 1.0)

    journal_dummies = add_dummies(df, "journal_short", drop_first=True)
    year_dummies = add_dummies(df, "year", drop_first=True)

    specs = []

    def fit(controls, label2):
        X, cols = build_design(df, [focal_var], controls)
        res = ols_robust(df["log_cites"].values, X)
        idx = 1  # focal var is column 1 after intercept
        b = res["beta"][idx]
        s = res["se"][idx]
        ci_lo = b - 1.96 * s
        ci_hi = b + 1.96 * s
        specs.append({
            "focal": label,
            "spec": label2,
            "coef": round(b, 4),
            "se": round(s, 4),
            "ci_lo_95": round(ci_lo, 4),
            "ci_hi_95": round(ci_hi, 4),
            "n": res["n"],
            "r2": round(res["r2"], 4),
        })

    fit([], "1_no_controls")
    fit(journal_dummies, "2_journal_FE")
    fit(journal_dummies + year_dummies, "3_journal_year_FE")
    fit(journal_dummies + year_dummies + topic_cols, "4_journal_year_topic_FE")

    return specs


def main():
    # --- Load ---
    llm = pd.read_csv(BASE / "llm_size_of_finding_per_article.csv")
    regex_df = pd.read_csv(BASE / "size_of_finding_per_article_v2.csv")
    cites = pd.read_csv(BASE / "citation_and_latency_per_article.csv")
    topics = pd.read_csv(BASE / "topic_flags_per_article.csv")
    abstracts = pd.read_csv(BASE / "merged_abstracts_all_journals.csv")

    # Normalize DOI for joining
    for d in (llm, regex_df, cites, topics, abstracts):
        d["doi"] = d["doi"].astype(str).str.lower().str.strip()

    # Normalize journal codes
    for d in (cites,):
        d["journal_short"] = d["journal_short"].str.upper()
    for d in (regex_df, topics, abstracts):
        d["journal_short"] = d["journal_short"].astype(str).str.upper()

    print(f"LLM rows: {len(llm)}, regex rows: {len(regex_df)}")
    # join LLM + regex for output 1
    keep_regex = ["doi"] + CATEGORIES
    merged = llm.merge(
        regex_df[keep_regex].rename(columns={c: f"regex_{c}" for c in CATEGORIES}),
        on="doi",
        how="left",
    )
    merged.to_csv(BASE / "llm_size_of_finding_per_article.csv", index=False)
    print(f"Wrote llm_size_of_finding_per_article.csv ({len(merged)} rows)")

    # --- Comparison ---
    # Restrict to abstracts that exist and are >=30 chars (LLM was run on those;
    # comparison should also use the same population)
    abstracts["abstract_text"] = abstracts["abstract_text"].fillna("")
    abstracts["has_abstract"] = abstracts["abstract_text"].str.len() >= 30
    abstr_dois = set(abstracts.loc[abstracts["has_abstract"], "doi"])
    sub_llm = llm[llm["doi"].isin(abstr_dois)].copy()
    sub_reg = regex_df[regex_df["doi"].isin(abstr_dois)][["doi"] + CATEGORIES].copy()
    cmp_df = compute_comparison(sub_llm[["doi"] + CATEGORIES], sub_reg)
    cmp_df.to_csv(BASE / "llm_vs_regex_comparison.csv", index=False)
    print("\n=== llm_vs_regex_comparison.csv ===")
    print(cmp_df.to_string(index=False))

    # --- Examples of disagreement ---
    sub_m = sub_llm.merge(sub_reg, on="doi", suffixes=("_llm", "_regex"))
    sub_m = sub_m.merge(abstracts[["doi", "title", "abstract_text", "journal_short", "year"]], on="doi", how="left")
    examples = []
    # mechanism: LLM yes, regex no
    cand = sub_m[(sub_m["mechanism_llm"] == 1) & (sub_m["mechanism_regex"] == 0)].head(2)
    for _, r in cand.iterrows():
        examples.append({
            "case": "mechanism: LLM yes, regex no",
            "doi": r["doi"],
            "title": r["title"],
            "abstract_excerpt": (r["abstract_text"] or "")[:400],
        })
    # mechanism: LLM no, regex yes
    cand = sub_m[(sub_m["mechanism_llm"] == 0) & (sub_m["mechanism_regex"] == 1)].head(1)
    for _, r in cand.iterrows():
        examples.append({
            "case": "mechanism: LLM no, regex yes",
            "doi": r["doi"],
            "title": r["title"],
            "abstract_excerpt": (r["abstract_text"] or "")[:400],
        })
    ex_df = pd.DataFrame(examples)
    ex_df.to_csv(BASE / "llm_examples_disagreement.csv", index=False)
    print(f"\nWrote llm_examples_disagreement.csv ({len(ex_df)} rows)")

    # --- Regression ---
    # Restrict to 2015-2022 JHE+HE, with citation count present and abstract present
    cites_keep = cites[["doi", "journal_short", "year", "n_citations"]].copy()
    df = sub_llm.merge(cites_keep, on="doi", how="inner")
    df = df.merge(topics[["doi"] + [c for c in topics.columns if c.startswith("t_")]], on="doi", how="left")
    df["year"] = df["year"].astype(int)
    df = df[(df["year"] >= 2015) & (df["year"] <= 2022)]
    df = df[df["journal_short"].isin(["JHE", "HE"])]
    df = df[df["n_citations"].notna()]
    print(f"\nRegression sample: {len(df)} (2015-2022 JHE+HE, with cites)")

    topic_cols = [c for c in df.columns if c.startswith("t_")]
    # drop topic cols with zero variance (constant) to avoid singularity
    nonconst = [c for c in topic_cols if df[c].nunique() > 1]
    print(f"Topic cols used: {len(nonconst)}")

    all_results = []

    # Spec set A: mechanism (binary flag)
    df["mechanism_bin"] = df["mechanism"].astype(int)
    all_results.extend(run_specs(df, "mechanism_bin", "mechanism (binary flag)", nonconst))

    # Spec set B: lift_intensity (continuous 0-3)
    df["lift_intensity_c"] = df["lift_intensity"].astype(float)
    all_results.extend(run_specs(df, "lift_intensity_c", "lift_intensity (continuous 0-3)", nonconst))

    # Spec set C: primary_lift == "mechanism" (exclusive binary)
    df["mechanism_primary"] = (df["primary_lift"] == "mechanism").astype(int)
    all_results.extend(run_specs(df, "mechanism_primary", "primary_lift==mechanism (exclusive)", nonconst))

    # Also: for each of the 6 categories, run fully-controlled spec — useful to
    # see if regex-flagged "penalties" persist or vanish under LLM.
    for cat in CATEGORIES:
        df[f"{cat}_bin"] = df[cat].astype(int)
        if df[f"{cat}_bin"].nunique() < 2:
            continue
        specs = run_specs(df, f"{cat}_bin", f"{cat} (binary flag)", nonconst)
        # only keep fully-controlled spec for the others
        if cat == "mechanism":
            continue  # already covered above
        all_results.extend([s for s in specs if s["spec"] == "4_journal_year_topic_FE"])

    reg_df = pd.DataFrame(all_results)
    reg_df.to_csv(BASE / "llm_mechanism_premium.csv", index=False)
    print("\n=== llm_mechanism_premium.csv ===")
    print(reg_df.to_string(index=False))


if __name__ == "__main__":
    main()
