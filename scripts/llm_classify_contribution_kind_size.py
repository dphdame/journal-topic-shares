"""
Sonnet 4.6 classifier for contribution KIND and SIZE in health-economics abstracts.

Inputs:
  merged_abstracts_all_journals_v2.csv  (3371 rows; 2725 with usable abstracts)

Outputs:
  llm_contribution_size_kind.csv
  llm_contribution_size_kind_checkpoint.jsonl   (incremental)

Uses prompt caching on the long system prompt (>1024 tokens).
Concurrency: 8 threads. Checkpoint every result.
"""
import os
import sys
import json
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

try:
    import anthropic
except ImportError:
    sys.stderr.write("ERROR: pip install --user anthropic\n")
    sys.exit(1)

API_KEY = os.environ.get("ANTHROPIC_API_KEY")
if not API_KEY:
    sys.stderr.write("ERROR: ANTHROPIC_API_KEY not set\n")
    sys.exit(1)

BASE = Path("/Users/victoriaperez/Library/CloudStorage/GoogleDrive-victoriaeperez@gmail.com/My Drive/Projects/TooEarly/data/journal_topic_shares")
INPUT = BASE / "merged_abstracts_all_journals_v2.csv"
OUTPUT = BASE / "llm_contribution_size_kind.csv"
CHECKPOINT = BASE / "llm_contribution_size_kind_checkpoint.jsonl"

MODEL = "claude-sonnet-4-6"
MAX_TOKENS = 400
MAX_WORKERS = 8
ABSTRACT_TRUNCATE = 2000

VALID_KINDS = {
    "new_data", "new_setting", "new_method", "mechanism",
    "policy_counterfactual", "precision_quantification",
    "application", "descriptive", "replication", "theoretical",
}
VALID_SIZES = {"small", "medium", "large", "foundational"}
VALID_CONF = {"low", "medium", "high"}

SYSTEM_PROMPT = """You are an experienced health-economics referee judging the SUBSTANTIVE contribution of journal articles from their abstracts. You return ONLY a single JSON object, nothing else.

Your job is a JUDGMENT task: what KIND of contribution is this, and how BIG of an advance over prior literature is it? Don't just match keywords — the abstract is advertising; you are evaluating.

================================================================
CONTRIBUTION_KIND — pick the SINGLE best label for the paper's PRIMARY lift:

- new_data: new dataset, newly linked records, newly digitized historical data, or newly available administrative data not previously used.
- new_setting: first study of a particular policy, country, time period, or population (regardless of method).
- new_method: new estimator, identification strategy, measurement framework, or analytical method.
- mechanism: identifies/tests the CAUSAL CHANNEL or mediator. Engages with *why*, not just whether. Must explicitly discuss pathway/channel/mediator.
- policy_counterfactual: simulates a policy not implemented; extrapolates from a structural model to a counterfactual scenario.
- precision_quantification: sharper, larger-sample, or better-identified estimate of a KNOWN parameter or relationship.
- application: applies established methods to an additional setting without methodological lift; an additional estimate in an existing literature.
- descriptive: describes a pattern, distribution, or correlation without causal identification.
- replication: re-estimates a prior published finding.
- theoretical: pure theory / formal modeling without empirical estimation.

================================================================
CONTRIBUTION_SIZE — judge how big an advance over prior literature this actually is:

- small: an additional estimate in an existing literature; narrow setting; incremental finding. MOST applications and most descriptive papers fall here. Default for routine work.
- medium: substantively advances an existing question — rules out a candidate explanation, sharpens a contested estimate with notably better identification, extends a known result to an important new setting.
- large: opens a new line of inquiry within the field, reshapes how researchers think about a question, provides the first credibly causal estimate of an important effect, or introduces a method/data that other researchers will reuse.
- foundational: seminal — the kind of paper that becomes a reference point for the next decade. Should be RARE (well under 5%). Reserve for abstracts that announce multi-method evidence on a previously-intractable question, or that explicitly redefine how a problem is framed.

CALIBRATION EXAMPLES:
- "We examine the effect of state X health policy on outcome Y using DiD on state administrative data, finding effects of magnitude Z." → application, small
- "We propose an identification strategy for sorting-on-unobservables in healthcare utilization, applied to a 10-million-record panel, finding prior estimates overstated by 40%." → new_method, medium
- "Using a 50,000-person RCT in a low-income setting, we provide the first causal evidence that intervention X affects long-run outcome Y, with implications for cash-transfer literature." → new_setting (or new_data), large
- foundational: very rare; requires explicit multi-method or paradigm-shifting framing.

================================================================
SIZE_CONFIDENCE — how cleanly the abstract supports your size judgment:

- high: abstract clearly states sample size, effect magnitudes, identifying variation, AND explicit advance-over-literature.
- medium: abstract supports your judgment but key details are absent (e.g., effect size missing, advance not explicit).
- low: judgment is necessarily impressionistic; abstract is short, vague, or non-standard.

================================================================
DECISION DISCIPLINE:
- If you can't determine whether identification is causal, prefer "application" + "small".
- "First study of X" claims are common; only credit "large" if the question is important AND the design is credible.
- A new dataset by itself is not large unless the abstract makes clear it unlocks a previously-intractable question.
- Methodological novelty without empirical bite: small or medium new_method, rarely large.
- Mechanism papers: be strict. Must explicitly test a channel, not just report correlated outcomes.

================================================================
OUTPUT FORMAT (strict JSON, no markdown, no preamble, no trailing commentary):

{
  "contribution_kind": "new_data" | "new_setting" | "new_method" | "mechanism" | "policy_counterfactual" | "precision_quantification" | "application" | "descriptive" | "replication" | "theoretical",
  "contribution_size": "small" | "medium" | "large" | "foundational",
  "size_confidence": "low" | "medium" | "high",
  "rationale": "1-sentence justification, max 30 words"
}

Return ONLY this JSON object."""


def build_user_message(doi: str, title: str, abstract: str) -> str:
    abstract = abstract[:ABSTRACT_TRUNCATE]
    return f"DOI: {doi}\nTitle: {title}\n\nAbstract:\n{abstract}"


def load_checkpoint() -> dict:
    done = {}
    if CHECKPOINT.exists():
        with open(CHECKPOINT, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    done[rec["doi"]] = rec
                except Exception:
                    pass
    return done


_lock = threading.Lock()


def append_checkpoint(rec: dict):
    with _lock:
        with open(CHECKPOINT, "a") as f:
            f.write(json.dumps(rec) + "\n")


def empty_result(doi: str, reason: str) -> dict:
    return {
        "doi": doi,
        "contribution_kind": "descriptive",
        "contribution_size": "small",
        "size_confidence": "low",
        "rationale": reason,
        "_reason": reason,
        "_input_tokens": 0,
        "_output_tokens": 0,
        "_cache_read_tokens": 0,
        "_cache_creation_tokens": 0,
    }


def classify_one(client, doi: str, title: str, abstract: str, attempt: int = 0) -> dict:
    if not abstract or len(abstract) < 50:
        return empty_result(doi, "abstract too short")
    try:
        resp = client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=[
                {
                    "type": "text",
                    "text": SYSTEM_PROMPT,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=[
                {"role": "user", "content": build_user_message(doi, title or "", abstract)}
            ],
        )
        usage = resp.usage
        text = resp.content[0].text.strip() if resp.content else ""
        if text.startswith("```"):
            text = text.strip("`")
            if text.lower().startswith("json"):
                text = text[4:]
            text = text.strip()
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1:
            raise ValueError(f"no JSON in: {text[:200]}")
        parsed = json.loads(text[start:end + 1])

        kind = str(parsed.get("contribution_kind", "")).strip()
        size = str(parsed.get("contribution_size", "")).strip()
        conf = str(parsed.get("size_confidence", "")).strip()
        rationale = str(parsed.get("rationale", ""))[:240]

        if kind not in VALID_KINDS:
            kind = "application"
        if size not in VALID_SIZES:
            size = "small"
        if conf not in VALID_CONF:
            conf = "low"

        return {
            "doi": doi,
            "contribution_kind": kind,
            "contribution_size": size,
            "size_confidence": conf,
            "rationale": rationale,
            "_reason": "ok",
            "_input_tokens": getattr(usage, "input_tokens", 0) or 0,
            "_output_tokens": getattr(usage, "output_tokens", 0) or 0,
            "_cache_read_tokens": getattr(usage, "cache_read_input_tokens", 0) or 0,
            "_cache_creation_tokens": getattr(usage, "cache_creation_input_tokens", 0) or 0,
        }
    except Exception as e:
        if attempt < 3:
            time.sleep(2 ** attempt)
            return classify_one(client, doi, title, abstract, attempt + 1)
        return empty_result(doi, f"error: {type(e).__name__}: {str(e)[:200]}")


def main():
    t0 = time.time()
    df = pd.read_csv(INPUT)
    df["abstract_text"] = df["abstract_text"].fillna("")
    df["title"] = df["title"].fillna("")
    df["doi"] = df["doi"].astype(str)

    done = load_checkpoint()
    sys.stderr.write(f"Loaded {len(done)} from checkpoint\n")

    pending = []
    for _, row in df.iterrows():
        doi = row["doi"]
        if doi in done and done[doi].get("_reason") == "ok":
            continue
        pending.append((doi, row["title"], row["abstract_text"]))

    sys.stderr.write(f"Pending: {len(pending)} of {len(df)}\n")
    sys.stderr.flush()

    if pending:
        client = anthropic.Anthropic(api_key=API_KEY)
        completed_count = 0
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futures = {ex.submit(classify_one, client, d, t, a): d for d, t, a in pending}
            for fut in as_completed(futures):
                doi = futures[fut]
                try:
                    res = fut.result()
                except Exception as e:
                    res = empty_result(doi, f"future_error: {e}")
                done[doi] = res
                append_checkpoint(res)
                completed_count += 1
                if completed_count % 50 == 0:
                    elapsed = time.time() - t0
                    rate = completed_count / elapsed if elapsed > 0 else 0
                    sys.stderr.write(
                        f"  done={completed_count}/{len(pending)} "
                        f"rate={rate:.1f}/s elapsed={elapsed:.0f}s\n"
                    )
                    sys.stderr.flush()

    # write final CSV
    rows = []
    for _, row in df.iterrows():
        doi = row["doi"]
        r = dict(done.get(doi, empty_result(doi, "not_processed")))
        r["journal_short"] = row.get("journal_short", "")
        r["year"] = row.get("year", "")
        rows.append(r)

    out_df = pd.DataFrame(rows)
    out_cols = [
        "doi", "journal_short", "year",
        "contribution_kind", "contribution_size", "size_confidence", "rationale",
        "_reason", "_input_tokens", "_output_tokens",
        "_cache_read_tokens", "_cache_creation_tokens",
    ]
    out_df = out_df[out_cols]
    out_df.to_csv(OUTPUT, index=False)
    sys.stderr.write(f"Wrote {OUTPUT} ({len(out_df)} rows)\n")

    tot_in = out_df["_input_tokens"].sum()
    tot_out = out_df["_output_tokens"].sum()
    tot_cr = out_df["_cache_read_tokens"].sum()
    tot_cc = out_df["_cache_creation_tokens"].sum()
    # Sonnet 4.5/4.6 pricing: input $3/MTok, output $15/MTok, cache write $3.75/MTok, cache read $0.30/MTok
    cost = (tot_in / 1e6) * 3.0 + (tot_out / 1e6) * 15.0 + (tot_cc / 1e6) * 3.75 + (tot_cr / 1e6) * 0.30
    sys.stderr.write(
        f"Tokens: input={tot_in} output={tot_out} cache_read={tot_cr} cache_create={tot_cc}\n"
        f"Estimated cost: ${cost:.3f}\n"
        f"Wall: {time.time() - t0:.0f}s\n"
    )
    print(json.dumps({
        "input_tokens": int(tot_in),
        "output_tokens": int(tot_out),
        "cache_read_tokens": int(tot_cr),
        "cache_creation_tokens": int(tot_cc),
        "estimated_cost_usd": round(cost, 4),
        "wall_seconds": round(time.time() - t0, 1),
        "n_classified": int((out_df["_reason"] == "ok").sum()),
        "n_total": len(out_df),
    }))


if __name__ == "__main__":
    main()
