#!/usr/bin/env python3
"""Fetch missing abstracts from OpenAlex API."""
import json
import time
import sys
from pathlib import Path
import urllib.request
import urllib.parse
import urllib.error
import pandas as pd

BASE_DIR = Path(__file__).parent
INPUT_CSV = BASE_DIR / "merged_abstracts_all_journals_v2.csv"
OUTPUT_JSON = BASE_DIR / "openalex_abstracts.json"

MAILTO = "victoriaeperez@gmail.com"
USER_AGENT = "TETS-research/1.0 (mailto:victoriaeperez@gmail.com)"
SLEEP = 0.15


def reconstruct_abstract(idx):
    if not idx or not isinstance(idx, dict):
        return None
    words = sorted((pos, word) for word, ps in idx.items() for pos in ps)
    return " ".join(w for _, w in words)


def fetch_doi(doi: str):
    """Returns dict or None."""
    safe_doi = urllib.parse.quote(doi, safe="/:")
    url = f"https://api.openalex.org/works/doi:{safe_doi}?mailto={MAILTO}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data
    except urllib.error.HTTPError as e:
        return {"_error": f"HTTP {e.code}"}
    except Exception as e:
        return {"_error": str(e)}


def needs_abstract(row):
    if row.get("abstract_source") == "missing":
        return True
    txt = row.get("abstract_text")
    if pd.isna(txt) or not isinstance(txt, str) or len(txt.strip()) < 30:
        return True
    return False


def main():
    df = pd.read_csv(INPUT_CSV)
    df = df[(df["year"] >= 2015) & (df["year"] <= 2025)].copy()
    needs_mask = df.apply(needs_abstract, axis=1)
    targets = df[needs_mask].copy()
    print(f"Total target DOIs: {len(targets)}", flush=True)
    print(f"By journal:\n{targets.groupby('journal_short').size()}", flush=True)

    # Resume if output exists
    existing = {}
    if OUTPUT_JSON.exists():
        with open(OUTPUT_JSON) as f:
            for rec in json.load(f):
                existing[rec["doi"]] = rec
        print(f"Resuming: {len(existing)} already fetched", flush=True)

    results = list(existing.values())
    stats = {"queried": 0, "matched": 0, "with_abstract": 0, "errors": 0}
    per_journal = {}

    start = time.time()
    for i, row in enumerate(targets.itertuples(index=False)):
        doi = row.doi
        if not isinstance(doi, str) or not doi:
            continue
        if doi in existing:
            continue
        journal = row.journal_short
        per_journal.setdefault(journal, {"queried": 0, "matched": 0, "abstract": 0})

        stats["queried"] += 1
        per_journal[journal]["queried"] += 1

        data = fetch_doi(doi)
        time.sleep(SLEEP)

        if data is None or "_error" in (data or {}):
            stats["errors"] += 1
            err = (data or {}).get("_error", "none")
            if "404" not in err:
                print(f"  [{i+1}/{len(targets)}] {doi} ERROR: {err}", flush=True)
            continue

        stats["matched"] += 1
        per_journal[journal]["matched"] += 1

        abstract_idx = data.get("abstract_inverted_index")
        abstract = reconstruct_abstract(abstract_idx)
        has_good = bool(abstract) and len(abstract) >= 100

        rec = {
            "doi": doi,
            "journal_short": journal,
            "year": int(row.year) if pd.notna(row.year) else None,
            "title": data.get("title") or data.get("display_name"),
            "abstract": abstract if has_good else None,
            "openalex_cited_by_count": data.get("cited_by_count"),
            "openalex_id": data.get("id"),
        }
        results.append(rec)
        if has_good:
            stats["with_abstract"] += 1
            per_journal[journal]["abstract"] += 1

        if (i + 1) % 50 == 0:
            elapsed = time.time() - start
            print(
                f"  Progress: {i+1}/{len(targets)} "
                f"(queried={stats['queried']} matched={stats['matched']} "
                f"abstracts={stats['with_abstract']} errors={stats['errors']}) "
                f"{elapsed:.1f}s",
                flush=True,
            )
            # Save checkpoint
            with open(OUTPUT_JSON, "w") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)

    # Final save
    with open(OUTPUT_JSON, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    elapsed = time.time() - start
    print(f"\nDone in {elapsed:.1f}s", flush=True)
    print(f"Stats: {stats}", flush=True)
    print(f"Per journal: {json.dumps(per_journal, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
