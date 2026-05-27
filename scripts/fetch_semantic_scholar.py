#!/usr/bin/env python3
"""
Fill abstract gaps via Semantic Scholar Graph API.

Reads merged_abstracts_all_journals.csv, identifies rows where
abstract_source == 'missing' OR abstract_text is empty/null, queries
Semantic Scholar one DOI at a time (rate-limited ~1 req/sec), and writes:

  - semantic_scholar_abstracts.json   (successful retrievals only)
  - merged_abstracts_all_journals_v2.csv (merged result)
"""
from __future__ import annotations

import csv
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

BASE_DIR = Path(
    "/Users/victoriaperez/Library/CloudStorage/GoogleDrive-victoriaeperez@gmail.com/"
    "My Drive/Projects/TooEarly/data/journal_topic_shares"
)
INPUT_CSV = BASE_DIR / "merged_abstracts_all_journals.csv"
OUTPUT_JSON = BASE_DIR / "semantic_scholar_abstracts.json"
OUTPUT_CSV = BASE_DIR / "merged_abstracts_all_journals_v2.csv"

USER_AGENT = "TETS-research/1.0 (mailto:victoriaeperez@gmail.com)"
ENDPOINT = (
    "https://api.semanticscholar.org/graph/v1/paper/DOI:{doi}"
    "?fields=abstract,title,year,citationCount,openAccessPdf"
)
SLEEP_BETWEEN = 1.1  # seconds, per task spec
RATE_LIMIT_BACKOFF = 5.0
MIN_ABSTRACT_LEN = 100
PRIORITY = ["AJHE", "JHE", "HE", "IJHEM"]
TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")


def strip_html(text: str | None) -> str:
    if not text:
        return ""
    cleaned = TAG_RE.sub(" ", text)
    cleaned = cleaned.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    cleaned = cleaned.replace("&quot;", '"').replace("&#39;", "'")
    return WS_RE.sub(" ", cleaned).strip()


def fetch_one(doi: str) -> tuple[str, dict | None, int | None]:
    """Return (status, payload_or_none, http_status).

    status in {"ok", "not_found", "rate_limited", "server_error",
               "no_abstract", "short_abstract", "error"}
    """
    encoded = urllib.parse.quote(doi, safe="")
    url = ENDPOINT.format(doi=encoded)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            body = resp.read().decode("utf-8")
            data = json.loads(body)
            return ("ok", data, resp.status)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return ("not_found", None, 404)
        if e.code == 429:
            return ("rate_limited", None, 429)
        return ("server_error", None, e.code)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
        return ("error", {"err": str(e)}, None)


def fetch_with_retry(doi: str) -> tuple[str, dict | None]:
    status, payload, http_status = fetch_one(doi)
    if status == "rate_limited":
        time.sleep(RATE_LIMIT_BACKOFF)
        status, payload, http_status = fetch_one(doi)
    return (status, payload)


def main() -> int:
    # Read input
    with INPUT_CSV.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        rows = list(reader)

    # Identify missing rows, ordered by priority
    missing_rows: list[dict] = []
    for r in rows:
        src = r.get("abstract_source", "")
        txt = (r.get("abstract_text") or "").strip()
        if src == "missing" or not txt:
            missing_rows.append(r)

    def sort_key(r: dict) -> tuple[int, str]:
        j = r.get("journal_short", "")
        return (PRIORITY.index(j) if j in PRIORITY else 99, r.get("doi", ""))

    missing_rows.sort(key=sort_key)

    print(f"Total rows: {len(rows)}")
    print(f"Missing rows to query: {len(missing_rows)}")
    by_journal = Counter(r["journal_short"] for r in missing_rows)
    print("Missing per journal:")
    for j in PRIORITY:
        print(f"  {j}: {by_journal.get(j, 0)}")
    print()

    # Counters
    attempts = Counter()
    success = Counter()
    not_found = Counter()
    no_abstract = Counter()
    short_abstract = Counter()
    rate_limited = Counter()
    server_error = Counter()
    other_error = Counter()

    successful: list[dict] = []
    by_doi_abstract: dict[str, str] = {}

    t_start = time.time()
    last_progress = t_start
    for i, r in enumerate(missing_rows, 1):
        doi = r.get("doi", "").strip()
        journal = r.get("journal_short", "")
        attempts[journal] += 1
        if not doi:
            other_error[journal] += 1
            continue
        status, payload = fetch_with_retry(doi)
        if status == "ok" and payload is not None:
            abstract_raw = payload.get("abstract")
            abstract = strip_html(abstract_raw) if abstract_raw else ""
            if not abstract:
                no_abstract[journal] += 1
            elif len(abstract) < MIN_ABSTRACT_LEN:
                short_abstract[journal] += 1
            else:
                success[journal] += 1
                successful.append(
                    {
                        "doi": doi,
                        "journal_short": journal,
                        "year": r.get("year", ""),
                        "title": payload.get("title") or r.get("title", ""),
                        "abstract": abstract,
                        "citationCount": payload.get("citationCount"),
                    }
                )
                by_doi_abstract[doi] = abstract
        elif status == "not_found":
            not_found[journal] += 1
        elif status == "rate_limited":
            rate_limited[journal] += 1
        elif status == "server_error":
            server_error[journal] += 1
        else:
            other_error[journal] += 1

        # progress
        now = time.time()
        if now - last_progress > 30 or i == len(missing_rows):
            elapsed = now - t_start
            rate = i / elapsed if elapsed > 0 else 0
            remaining = (len(missing_rows) - i) / rate if rate > 0 else 0
            print(
                f"  [{i}/{len(missing_rows)}] elapsed={elapsed:.0f}s "
                f"eta={remaining:.0f}s success_so_far={sum(success.values())}",
                flush=True,
            )
            last_progress = now

        time.sleep(SLEEP_BETWEEN)

    t_elapsed = time.time() - t_start

    # Write successful JSON
    with OUTPUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(successful, f, ensure_ascii=False, indent=2)

    # Write merged CSV v2
    out_field_order = [
        "journal_short",
        "doi",
        "year",
        "title",
        "abstract_source",
        "abstract_text",
    ]
    # ensure full fieldnames preserved if extra
    for fn in fieldnames:
        if fn not in out_field_order:
            out_field_order.append(fn)

    with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=out_field_order)
        writer.writeheader()
        for r in rows:
            doi = r.get("doi", "").strip()
            src = r.get("abstract_source", "")
            txt = (r.get("abstract_text") or "").strip()
            new_row = dict(r)
            if (src == "missing" or not txt) and doi in by_doi_abstract:
                new_row["abstract_source"] = "semantic_scholar"
                new_row["abstract_text"] = by_doi_abstract[doi]
            # normalize "missing" rows that stayed missing
            elif not txt:
                new_row["abstract_source"] = "missing"
                new_row["abstract_text"] = ""
            writer.writerow(new_row)

    # Coverage after merge
    coverage: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "have": 0})
    by_source_journal = Counter()
    with OUTPUT_CSV.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            year_s = r.get("year", "")
            try:
                y = int(year_s)
            except ValueError:
                y = None
            if y is None or not (2015 <= y <= 2025):
                continue
            j = r["journal_short"]
            coverage[j]["total"] += 1
            txt = (r.get("abstract_text") or "").strip()
            src = r.get("abstract_source", "")
            if txt and src != "missing":
                coverage[j]["have"] += 1
                by_source_journal[(j, src)] += 1

    print()
    print("=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(f"Total elapsed: {t_elapsed:.1f}s ({t_elapsed/60:.1f} min)")
    print()
    print(
        f"{'Journal':<8} {'Tried':>6} {'OK':>5} {'NoAbs':>6} {'Short':>6} "
        f"{'404':>5} {'429':>5} {'5xx':>5} {'Other':>6}"
    )
    for j in PRIORITY:
        print(
            f"{j:<8} {attempts[j]:>6} {success[j]:>5} {no_abstract[j]:>6} "
            f"{short_abstract[j]:>6} {not_found[j]:>5} {rate_limited[j]:>5} "
            f"{server_error[j]:>5} {other_error[j]:>6}"
        )

    print()
    print("Final coverage (2015-2025, after Crossref + PubMed + Semantic Scholar):")
    print(f"{'Journal':<8} {'Total':>6} {'Have':>6} {'Pct':>6}")
    for j in PRIORITY:
        c = coverage[j]
        pct = (100.0 * c["have"] / c["total"]) if c["total"] else 0.0
        print(f"{j:<8} {c['total']:>6} {c['have']:>6} {pct:>5.1f}%")

    print()
    print("By source × journal:")
    sources = sorted({s for (_, s) in by_source_journal})
    header = f"{'Journal':<8} " + " ".join(f"{s:>16}" for s in sources)
    print(header)
    for j in PRIORITY:
        print(f"{j:<8} " + " ".join(f"{by_source_journal[(j, s)]:>16}" for s in sources))

    print()
    print(f"Wrote: {OUTPUT_JSON}")
    print(f"Wrote: {OUTPUT_CSV}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
