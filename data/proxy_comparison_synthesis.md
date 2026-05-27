# Proxy Comparison Synthesis: What Counts as "Important" Across Four Health-Economics Journals

Three proxies for importance were computed on Crossref-augmented data for *Journal of Health Economics* (JHE), *Health Economics* (HE), *American Journal of Health Economics* (AJHE), and *International Journal of Health Economics and Management* (IJHEM): raw article share by topic (2015-2025), citation-weighted topic share (2015-2022, to allow >=3 yrs accumulation), and publisher-workflow latency (days from Crossref `created` to `published-print`).

## Most informative individual finding

**JHE's median 2015-2022 article picked up 19 citations versus 7 for IJHEM** — nearly a 3x gap in field engagement per paper. Adjusting for topic mix barely moves this; the top-cited topics in IJHEM (hospital, LMIC, physician) earn 21-26% citation-weighted share on top-of-mind topics, yet the median IJHEM paper still draws fewer cites than the median paper in any other journal. The field reads JHE first.

## Top 3 ways citation-weighting changes the topic picture

1. **Drug/pharma is JHE's most-cited topic but only its 8th most-published.** Raw rank 8 -> citation-weight rank 1 (n=76; share moves from 9.7% of papers to 20.8% of citations; ratio 2.15). JHE publishes proportionally more physician_provider and child_health papers, but pharma papers carry the journal's citation share.
2. **Mental health is dramatically under-published relative to its citation pull at HE.** Raw rank 9 -> citation-weight rank 2 (n=94; 7.1% of papers, 13.8% of citations; ratio 1.94). Same pattern weaker in IJHEM. Mental-health papers are getting outsized engagement everywhere they appear.
3. **Physician/provider papers drop in every journal under citation weighting.** Raw rank 1 -> citation-weight rank 4 at JHE, rank 1 -> rank 6 at HE, rank 1 -> rank 3 at IJHEM. The most-published topic in three of four journals is not the most-read.

A secondary pattern: **managed_care** (HMOs/ACOs/capitation) and **maternal** show ratios <1 in JHE/HE — published more than they get cited.

## What latency adds

Publisher-workflow latency separates JHE from IJHEM cleanly: **median 45 days created-to-print for JHE vs 174 days for IJHEM** — a ~4x difference. HE sits at 82 days, AJHE at 80. The interpretation is heavily caveated: this is the gap between Crossref DOI registration and print issue assignment, not peer-review duration. But the size of the IJHEM gap is striking — it accumulates a 4-month inventory between online-first and print, where the others run 1-3 months. JHE's tight pipeline is consistent with its citation primacy: papers are reachable faster.

For HE and IJHEM, `days_to_publish_online` is essentially 0 (median 0, p75 0) — same-day registration and online publication. The print lag is the only workflow signal these journals carry.

## Where the proxies converge vs diverge

**Converge:** JHE leads on every proxy — highest cites per paper, fastest workflow, top-publishing in pharma which is also its top-cited topic. **Medicaid** and **hospital** appear in the top-5 raw-share *and* top-5 citation-weighted lists for HE, AJHE, and IJHEM, and high in JHE. These are the bedrock topics where publication volume and field engagement agree.

**Diverge:** *Physician/provider* (most-published in 3 journals, but ratio <1 in every journal that has enough volume to measure). *Mental health* (under-published vs cited in HE and IJHEM). *Drug/pharma* (under-published vs cited in JHE and AJHE; ratio 2.15 and 1.85 respectively). And *latency* tells a story the citation data confirms but doesn't predict: IJHEM is slow and lightly-cited; JHE is fast and heavily-cited; HE and AJHE are intermediate on both.

The article should lead with: **the most-published topic and the most-cited topic are different topics in every journal.** Citation weighting reranks JHE entirely (drug/pharma top instead of child_health) and elevates mental health from a mid-tier publishing topic to a top-2 read topic at HE.
