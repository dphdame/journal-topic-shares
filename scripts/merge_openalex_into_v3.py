#!/usr/bin/env python3
"""Merge OpenAlex abstracts into merged_abstracts_all_journals_v3.csv.

Source priority: crossref > pubmed > openalex > semantic_scholar.
Use the longest cleaned abstract when multiple sources have content.
"""
import json
import re
import pandas as pd
from pathlib import Path

BASE = Path(__file__).parent
V2 = BASE / "merged_abstracts_all_journals_v2.csv"
OPENALEX = BASE / "openalex_abstracts.json"
SEMANTIC = BASE / "semantic_scholar_abstracts.json"
V3 = BASE / "merged_abstracts_all_journals_v3.csv"

SOURCE_PRIORITY = {"crossref": 4, "pubmed": 3, "openalex": 2, "semantic_scholar": 1, "missing": 0}


def clean(text):
    if not isinstance(text, str):
        return ""
    # Strip JATS/HTML tags
    text = re.sub(r"<[^>]+>", " ", text)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def main():
    df = pd.read_csv(V2)
    with open(OPENALEX) as f:
        oa = json.load(f)
    oa_by_doi = {r["doi"]: r for r in oa if r.get("abstract")}
    print(f"OpenAlex usable abstracts: {len(oa_by_doi)}")

    # Also load semantic_scholar if missing-source flag exists
    ss_by_doi = {}
    if SEMANTIC.exists():
        with open(SEMANTIC) as f:
            ss = json.load(f)
        if isinstance(ss, list):
            for r in ss:
                if r.get("abstract"):
                    ss_by_doi[r["doi"]] = r
        elif isinstance(ss, dict):
            for d, r in ss.items():
                if r and r.get("abstract"):
                    ss_by_doi[d] = r
    print(f"Semantic Scholar usable abstracts: {len(ss_by_doi)}")

    new_source = df["abstract_source"].copy()
    new_text = df["abstract_text"].copy()
    new_cited_oa = pd.Series([None] * len(df), index=df.index, dtype="object")

    upgrades = {"openalex_filled": 0, "openalex_replaced": 0, "ss_filled": 0}

    for i, row in df.iterrows():
        doi = row["doi"]
        cur_source = row["abstract_source"]
        cur_text = clean(row["abstract_text"]) if pd.notna(row["abstract_text"]) else ""
        cur_priority = SOURCE_PRIORITY.get(cur_source, 0)
        cur_len = len(cur_text)
        cur_valid = cur_priority > 0 and cur_len >= 30

        # Candidates
        candidates = []
        if cur_valid:
            candidates.append((SOURCE_PRIORITY[cur_source], cur_len, cur_source, cur_text))

        if doi in oa_by_doi:
            oa_text = clean(oa_by_doi[doi]["abstract"])
            if len(oa_text) >= 100:
                candidates.append((SOURCE_PRIORITY["openalex"], len(oa_text), "openalex", oa_text))
            # Always set citation count if available
            cb = oa_by_doi[doi].get("openalex_cited_by_count")
            if cb is not None:
                new_cited_oa.at[i] = cb

        if doi in ss_by_doi:
            ss_text = clean(ss_by_doi[doi]["abstract"])
            if len(ss_text) >= 100:
                candidates.append((SOURCE_PRIORITY["semantic_scholar"], len(ss_text), "semantic_scholar", ss_text))

        if not candidates:
            continue

        # Pick by priority first, then length within priority? Spec says: priority order,
        # but use longest when multiple sources have content. Interpret as: among sources
        # tied at the highest priority bucket present, use longest. Practically: priority
        # then length.
        candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
        best = candidates[0]
        if best[2] != cur_source or best[3] != cur_text:
            if not cur_valid:
                if best[2] == "openalex":
                    upgrades["openalex_filled"] += 1
                elif best[2] == "semantic_scholar":
                    upgrades["ss_filled"] += 1
            else:
                if best[2] == "openalex":
                    upgrades["openalex_replaced"] += 1
            new_source.at[i] = best[2]
            new_text.at[i] = best[3]

    df["abstract_source"] = new_source
    df["abstract_text"] = new_text
    df["openalex_cited_by_count"] = new_cited_oa
    df.to_csv(V3, index=False)
    print(f"Wrote {V3}")
    print(f"Upgrades: {upgrades}")

    # Coverage report (2015-2025)
    df15 = df[(df["year"] >= 2015) & (df["year"] <= 2025)]
    print("\nFinal coverage 2015-2025:")
    for j, g in df15.groupby("journal_short"):
        total = len(g)
        have = (g["abstract_source"] != "missing").sum()
        have_with_text = ((g["abstract_source"] != "missing") & (g["abstract_text"].str.len() >= 30)).sum()
        print(f"  {j}: {have_with_text}/{total} = {have_with_text/total:.1%} (source-marked non-missing={have})")

    print("\nSource breakdown 2015-2025:")
    print(df15.groupby(["journal_short", "abstract_source"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
