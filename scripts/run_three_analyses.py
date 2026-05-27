"""
Three comparative analyses on Crossref-augmented health-econ journal data.
Task 1: Citation-weighted topic shares (2015-2022)
Task 2: Top-5 topic rank table per journal (2015-2025)
Task 3: Latency analysis (2015-2025)
"""
import json
import re
import pandas as pd
import numpy as np
from pathlib import Path

BASE = Path("/tmp")

# Topic keyword dictionary (reconstructed to match topic_year_share.csv topic set)
# Each topic is a list of regex word-boundary patterns.
TOPIC_KEYWORDS = {
    "maternal":             [r"matern", r"pregnan", r"prenatal", r"postnatal", r"postpartum", r"birth\s*weight", r"low\s*birth", r"obstetric"],
    "child_health":         [r"child(ren)?\b", r"infant", r"pediatric", r"adolescent", r"youth\b", r"school[-\s]age"],
    "mental_health":        [r"mental health", r"depression", r"anxiety", r"psychiatr", r"suicide", r"psycholog(?:ical|y)\s+(distress|wellbeing|health)"],
    "covid":                [r"covid", r"sars-?cov", r"pandemic", r"coronavirus"],
    "drug_pharma":          [r"pharmaceutic", r"\bdrug\b", r"prescription", r"opioid", r"medicare\s+part\s+d", r"\bgeneric drug", r"prescrib"],
    "lmic":                 [r"low[-\s]income\s+countr", r"developing\s+countr", r"sub[-\s]?saharan", r"africa\b", r"\bindia\b", r"\bchina\b", r"\bkenya\b", r"\bnigeria\b", r"\bbangladesh\b", r"\bmalawi\b", r"\bvietnam\b", r"\bindonesia\b", r"middle[-\s]income"],
    "aca_exchange":         [r"affordable care act", r"\baca\b", r"obamacare", r"health\s+insurance\s+exchang", r"marketplace"],
    "physician_provider":   [r"physician", r"provider", r"\bdoctor", r"primary care", r"specialist", r"\bgp\b", r"general practitioner"],
    "education_health":     [r"\beducation\b", r"\bschool", r"\bcollege\b", r"\buniversity\b", r"educational\s+attain", r"years\s+of\s+schooling"],
    "rct_experiment":       [r"randomi[sz]ed", r"\brct\b", r"experiment", r"field\s+experiment", r"random\s+assignment"],
    "medicaid":             [r"medicaid", r"chip\b", r"public\s+insurance", r"medi-?cal\b"],
    "longterm_care_aging":  [r"long[-\s]term\s+care", r"nursing\s+home", r"\baging\b", r"\belderly\b", r"older\s+adult", r"medicare\b(?!\s+part\s+d)", r"\bretirement"],
    "ai_ml":                [r"machine\s+learning", r"artificial\s+intelligen", r"\bai\b", r"neural\s+network", r"deep\s+learning", r"natural\s+language\s+process", r"algorithm(?:ic)?\b"],
    "managed_care":         [r"managed\s+care", r"hmo\b", r"accountable\s+care", r"\baco\b", r"capitation", r"value[-\s]based"],
    "hospital":             [r"hospital", r"inpatient", r"emergency\s+(?:department|room)", r"\bed\s+visit", r"readmission", r"length\s+of\s+stay"],
    "insurance_demand":     [r"insurance\s+(?:demand|choice|coverage)", r"adverse\s+selection", r"moral\s+hazard", r"deductible", r"copay", r"co[-\s]insurance", r"plan\s+choice", r"premium"],
    "race_disparities":     [r"\brace\b", r"\bracial", r"ethnic", r"\bblack\b", r"\bhispanic\b", r"\blatino\b", r"\bdisparit"],
    "smoking_tobacco":      [r"smoking", r"\btobacco", r"cigarette", r"\bvaping", r"e[-\s]?cigarette", r"\bnicotin"],
}

# Pre-compile patterns
COMPILED = {topic: [re.compile(p, re.IGNORECASE) for p in pats]
            for topic, pats in TOPIC_KEYWORDS.items()}


def classify(text):
    """Return list of matched topics. Multi-label allowed (matches behavior of topic_year_share.csv where shares per year can sum to >100%)."""
    if not text:
        return []
    matched = []
    for topic, patterns in COMPILED.items():
        for p in patterns:
            if p.search(text):
                matched.append(topic)
                break
    return matched


def load_merged_abstracts():
    """Return a dict {doi_lower: abstract_text}"""
    df = pd.read_csv(BASE / "merged_abstracts_all_journals.csv")
    df["abstract_text"] = df["abstract_text"].fillna("")
    df["doi_lower"] = df["doi"].str.lower()
    return dict(zip(df["doi_lower"], df["abstract_text"]))


def load_journal(short, abstract_lookup):
    path = BASE / f"crossref_augmented_{short}.json"
    with open(path) as f:
        data = json.load(f)
    rows = []
    for art in data:
        doi = art.get("DOI", "")
        title = " ".join(art.get("title", [])) if isinstance(art.get("title"), list) else (art.get("title") or "")
        abstract = art.get("abstract", "") or ""
        # Fall back to merged abstracts if crossref has none
        if not abstract.strip():
            abstract = abstract_lookup.get((doi or "").lower(), "")
        # Strip JATS XML tags
        abstract_clean = re.sub(r"<[^>]+>", " ", abstract)
        text = (title + " " + abstract_clean).strip()
        # Pub year
        pub = art.get("published-print") or art.get("published-online") or art.get("published") or art.get("created")
        year = None
        if isinstance(pub, dict):
            dp = pub.get("date-parts", [[None]])
            if dp and dp[0]:
                year = dp[0][0]
        # Citation count
        cites = art.get("is-referenced-by-count", 0) or 0
        # Latency fields (derive same way as augment script does — already in citation_and_latency_per_article.csv)
        topics = classify(text)
        rows.append({
            "journal_short": short,
            "doi": doi,
            "year": year,
            "title": title,
            "has_abstract": len(abstract_clean.strip()) > 50,
            "cites": cites,
            "topics": topics,
        })
    return pd.DataFrame(rows)


def main():
    journals = ["jhe", "he", "ajhe", "ijhem"]
    abstract_lookup = load_merged_abstracts()
    print(f"Loaded {len(abstract_lookup)} abstracts from merged file")
    dfs = []
    for j in journals:
        df = load_journal(j, abstract_lookup)
        print(f"{j}: {len(df)} articles, {df['has_abstract'].sum()} with abstracts")
        dfs.append(df)
    all_df = pd.concat(dfs, ignore_index=True)
    all_df["year"] = pd.to_numeric(all_df["year"], errors="coerce")

    # ----- TASK 1: Citation-weighted topic shares (2015-2022) -----
    win = all_df[(all_df["year"] >= 2015) & (all_df["year"] <= 2022)].copy()
    print(f"\nTask 1 window 2015-2022: {len(win)} articles total")

    # Explode topics; articles with no topics contribute to denominator but no topic row.
    # Denominator = total citations per journal in window (counted once per article)
    denom_articles = win.groupby("journal_short").size().rename("n_articles_total")
    denom_cites = win.groupby("journal_short")["cites"].sum().rename("cites_total")

    # For each topic, articles that match it
    rows_t1 = []
    for j in journals:
        sub = win[win["journal_short"] == j]
        n_total = len(sub)
        c_total = sub["cites"].sum()
        if n_total == 0:
            continue
        for topic in TOPIC_KEYWORDS:
            mask = sub["topics"].apply(lambda lst: topic in lst)
            n_t = int(mask.sum())
            c_t = int(sub.loc[mask, "cites"].sum())
            share_unw = 100 * n_t / n_total if n_total else 0
            share_cw = 100 * c_t / c_total if c_total else 0
            ratio = (share_cw / share_unw) if share_unw > 0 else np.nan
            rows_t1.append({
                "journal_short": j,
                "topic": topic,
                "n_articles_unweighted": n_t,
                "share_unweighted_pct": round(share_unw, 4),
                "share_citation_weighted_pct": round(share_cw, 4),
                "ratio_weighted_over_unweighted": round(ratio, 4) if pd.notna(ratio) else np.nan,
            })
    t1 = pd.DataFrame(rows_t1)
    t1.to_csv(BASE / "citation_weighted_share_2015_2022.csv", index=False)
    print(f"Wrote citation_weighted_share_2015_2022.csv ({len(t1)} rows)")

    # ----- TASK 2: Top-5 topic shares per journal 2015-2025 -----
    win2 = all_df[(all_df["year"] >= 2015) & (all_df["year"] <= 2025)].copy()
    rows_t2 = []
    for j in journals:
        sub = win2[win2["journal_short"] == j]
        n_total = len(sub)
        topic_counts = {}
        for topic in TOPIC_KEYWORDS:
            mask = sub["topics"].apply(lambda lst: topic in lst)
            topic_counts[topic] = int(mask.sum())
        df_tc = pd.DataFrame([
            {"topic": t, "share_pct": round(100 * c / n_total, 4) if n_total else 0}
            for t, c in topic_counts.items()
        ]).sort_values("share_pct", ascending=False).reset_index(drop=True)
        for rank in range(min(5, len(df_tc))):
            rows_t2.append({
                "journal_short": j,
                "rank": rank + 1,
                "topic": df_tc.loc[rank, "topic"],
                "share_pct": df_tc.loc[rank, "share_pct"],
            })
    t2 = pd.DataFrame(rows_t2)
    t2.to_csv(BASE / "top5_topics_by_journal_2015_2025.csv", index=False)
    print(f"Wrote top5_topics_by_journal_2015_2025.csv ({len(t2)} rows)")

    # ----- TASK 3: Latency analysis (2015-2025) -----
    lat = pd.read_csv(BASE / "citation_and_latency_per_article.csv")
    lat = lat[(lat["year"] >= 2015) & (lat["year"] <= 2025)]
    rows_t3 = []
    for j in journals:
        sub = lat[lat["journal_short"] == j]
        # Print
        s_print = sub["days_to_publish_print"].dropna()
        if len(s_print) > 0:
            rows_t3.append({
                "journal_short": j,
                "metric": "print",
                "n_with_data": int(len(s_print)),
                "p25_days": float(s_print.quantile(0.25)),
                "median_days": float(s_print.median()),
                "p75_days": float(s_print.quantile(0.75)),
                "min_days": float(s_print.min()),
                "max_days": float(s_print.max()),
            })
        # Online
        s_online = sub["days_to_publish_online"].dropna()
        if len(s_online) > 0:
            rows_t3.append({
                "journal_short": j,
                "metric": "online",
                "n_with_data": int(len(s_online)),
                "p25_days": float(s_online.quantile(0.25)),
                "median_days": float(s_online.median()),
                "p75_days": float(s_online.quantile(0.75)),
                "min_days": float(s_online.min()),
                "max_days": float(s_online.max()),
            })
    t3 = pd.DataFrame(rows_t3)
    t3.to_csv(BASE / "latency_summary_by_journal.csv", index=False)
    print(f"Wrote latency_summary_by_journal.csv ({len(t3)} rows)")

    # ----- Diagnostics for synthesis -----
    print("\n--- DIAGNOSTICS ---")
    # Median citations per journal 2015-2022
    print("\nPer-journal median citations 2015-2022:")
    for j in journals:
        sub = win[win["journal_short"] == j]
        print(f"  {j}: median={sub['cites'].median()}, mean={sub['cites'].mean():.1f}, n={len(sub)}")

    # Largest ratio_weighted_over_unweighted (positive and negative) — restrict to topics with n_articles_unweighted >= 5
    sub_t1 = t1[t1["n_articles_unweighted"] >= 5].copy()
    sub_t1 = sub_t1.dropna(subset=["ratio_weighted_over_unweighted"])
    print(f"\nLargest ratio (citation/article weight) — only topics with n>=5 in journal:")
    top_ratio = sub_t1.nlargest(5, "ratio_weighted_over_unweighted")
    bot_ratio = sub_t1.nsmallest(5, "ratio_weighted_over_unweighted")
    print("Top:")
    print(top_ratio.to_string())
    print("Bottom:")
    print(bot_ratio.to_string())

    # Top-5 most-cited topics per journal (per citation-weighted)
    print(f"\nTop-5 most CITED topics per journal:")
    for j in journals:
        sub = t1[t1["journal_short"] == j].nlargest(5, "share_citation_weighted_pct")
        print(f"  {j}:")
        for _, r in sub.iterrows():
            print(f"    {r['topic']}: cw_share={r['share_citation_weighted_pct']:.2f}%, unw_share={r['share_unweighted_pct']:.2f}%, n={r['n_articles_unweighted']}")

    # Top-5 ranking table
    print("\nTop-5 topics by journal (2015-2025, raw shares):")
    for j in journals:
        print(f"  {j}:")
        for _, r in t2[t2["journal_short"] == j].iterrows():
            print(f"    {r['rank']}. {r['topic']} ({r['share_pct']:.2f}%)")

    print("\nLatency summary:")
    print(t3.to_string())

    # Return useful tables
    return t1, t2, t3, all_df, win

if __name__ == "__main__":
    main()
