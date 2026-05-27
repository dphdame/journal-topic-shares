"""
Run the same fully-controlled spec (journal + year + topic FE) for each of the
6 categories using REGEX labels, restricted to 2015-2022 JHE+HE. Output goes
to regex_other_categories_premium.csv for comparison with the LLM version.
"""
import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path("/Users/victoriaperez/Library/CloudStorage/GoogleDrive-victoriaeperez@gmail.com/My Drive/Projects/TooEarly/data/journal_topic_shares")

CATEGORIES = ["new_data","new_setting","new_method","mechanism","policy_counterfactual","precision_quantification"]

def ols_robust(y, X):
    X = np.asarray(X, dtype=float); y = np.asarray(y, dtype=float).reshape(-1)
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    tss = ((y - y.mean())**2).sum()
    r2 = 1 - (resid**2).sum()/tss if tss>0 else float("nan")
    u = resid.reshape(-1,1)
    meat = X.T @ (X * (u**2))
    vcov = XtX_inv @ meat @ XtX_inv * (n / max(n-k,1))
    se = np.sqrt(np.maximum(np.diag(vcov), 0.0))
    return beta, se, r2, n


def add_dummies(df, col):
    levels = sorted(df[col].dropna().unique().tolist())[1:]
    cols = []
    for lev in levels:
        name = f"{col}__{lev}"
        df[name] = (df[col]==lev).astype(int)
        cols.append(name)
    return cols


def main():
    regex_df = pd.read_csv(BASE / "size_of_finding_per_article_v2.csv")
    cites = pd.read_csv(BASE / "citation_and_latency_per_article.csv")
    topics = pd.read_csv(BASE / "topic_flags_per_article.csv")

    for d in (regex_df, cites, topics):
        d["doi"] = d["doi"].astype(str).str.lower().str.strip()
        d["journal_short"] = d["journal_short"].astype(str).str.upper()

    df = regex_df.merge(cites[["doi","n_citations"]], on="doi", how="inner")
    df = df.merge(topics[["doi"] + [c for c in topics.columns if c.startswith("t_")]], on="doi", how="left")
    df["year"] = df["year"].astype(int)
    df = df[(df["year"]>=2015)&(df["year"]<=2022)]
    df = df[df["journal_short"].isin(["JHE","HE"])]
    df = df[df["n_citations"].notna()]
    df["log_cites"] = np.log(df["n_citations"].astype(float)+1.0)

    jd = add_dummies(df, "journal_short")
    yd = add_dummies(df, "year")
    tcols = [c for c in df.columns if c.startswith("t_") and df[c].nunique()>1]

    rows = []
    for cat in CATEGORIES:
        if df[cat].nunique() < 2:
            rows.append({"focal": cat, "spec":"4_journal_year_topic_FE_REGEX", "coef": float("nan"),
                         "se": float("nan"), "ci_lo_95": float("nan"), "ci_hi_95": float("nan"),
                         "n": len(df), "r2": float("nan"), "n_flagged": int(df[cat].sum())})
            continue
        X = np.column_stack([np.ones(len(df)), df[cat].values] + [df[c].values for c in jd+yd+tcols])
        b, s, r2, n = ols_robust(df["log_cites"].values, X)
        rows.append({
            "focal": cat,
            "spec": "4_journal_year_topic_FE_REGEX",
            "coef": round(float(b[1]),4),
            "se": round(float(s[1]),4),
            "ci_lo_95": round(float(b[1]-1.96*s[1]),4),
            "ci_hi_95": round(float(b[1]+1.96*s[1]),4),
            "n": n, "r2": round(r2,4),
            "n_flagged": int(df[cat].sum()),
        })
    out = pd.DataFrame(rows)
    out.to_csv(BASE / "regex_other_categories_premium.csv", index=False)
    print(out.to_string(index=False))

if __name__ == "__main__":
    main()
