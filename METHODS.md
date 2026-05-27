# Methods and Limitations

**Reading revealed preference from health-economics field-journal publications**

Companion methodology writeup for [*Well-Executed But Not Important*](https://tooearlytosay.com/research/methodology/well-executed-but-not-important/) on Too Early To Say.

Repository: `github.com/dphdame/journal-topic-shares`
Last updated: 2026-05-26

---

## 1. Data acquisition

### 1.1 Journals and ISSNs

Four health-economics field journals with comparable archives:

| Short | Journal | Publisher | ISSN | Archive |
|---|---|---|---|---|
| JHE | Journal of Health Economics | Elsevier | 0167-6296 | 1982-2026 |
| HE | Health Economics | Wiley | 1057-9230 | 1992-2026 |
| AJHE | American Journal of Health Economics | University of Chicago / ASHEcon | 2332-3493 | 2015-2026 |
| IJHEM | International Journal of Health Economics and Management | Springer | 2199-9023 | 2014-2026 |

Pre-2014 IJHEM content (when the journal was *International Journal of Health Care Finance and Economics*, ISSN 1389-6563) was not pulled.

### 1.2 Crossref pull

For each journal, paginated requests to `https://api.crossref.org/journals/{issn}/works?rows=100&select={fields}` with polite-pool User-Agent `TETS-research/1.0 (mailto:victoriaeperez@gmail.com)`. Records filtered to `type == "journal-article"` to exclude editorials, errata, and book reviews. Initial pull retrieved title, abstract, published date, type, authors, and container title; a second augmented pull added `is-referenced-by-count` (citation counts), `created`, `accepted`, `published-online`, and `published-print` for latency analysis.

Yields after filtering to research articles:

| Journal | Total | 2015-2025 only |
|---|---|---|
| JHE | 3,020 | 1,051 |
| HE | 4,098 | 1,811 |
| AJHE | 296 | 271 |
| IJHEM | 253 | 238 |

### 1.3 Abstract supplementation

Crossref abstract coverage varies sharply by publisher. Wiley deposits abstracts for HE (70% of 2015-2025 articles after stripping placeholders); Springer for IJHEM (17%); Elsevier (JHE) and Chicago (AJHE) deposit none. Each publisher has a different threshold for what counts as "deposit-worthy" metadata; the share of deposited abstracts is a publisher choice, not a property of the underlying content.

To close the gaps, three supplementation passes:

**PubMed / NCBI E-utilities** is the natural first source for medical and health-economics work. For each missing-abstract DOI, query `esearch.fcgi?db=pubmed&term={DOI}[aid]`, then `efetch.fcgi?db=pubmed&id={PMID}&retmode=xml&rettype=abstract`. Polite-pool rate of ~3 requests/second.

| Journal | DOIs queried | PMIDs matched | Abstracts retrieved |
|---|---|---|---|
| JHE | 1,047 | 973 | 959 |
| HE | 283 | 115 | 64 |
| AJHE | 271 | 25 | 25 |
| IJHEM | 195 | 194 | 192 |

JHE, HE, and IJHEM benefit substantially. AJHE does not: NLM indexes only 26 AJHE articles in total because AJHE is a young journal (2015-present) and Chicago does not aggressively push to PubMed.

**Semantic Scholar Graph API** is the next try. Public endpoint, no key required, rate-limited to ~1 request/second. Yield depends sharply on the journal: 13% hit rate on AJHE (33 new abstracts), 0.5% on HE (where the easiest abstracts already came from Crossref), 0% on JHE (the residual was mostly editorials and unindexed items). After Crossref + PubMed + Semantic Scholar, AJHE coverage was 21%, still the weakest.

**OpenAlex** closes most of the remaining gap. OpenAlex aggregates from publisher feeds, institutional repositories, and OA mirrors, and exposes abstracts via an inverted index that reconstructs cleanly. AJHE hit rate is 74% on previously-missing DOIs.

| Journal | Queried | New abstracts |
|---|---|---|
| JHE | 88 | 0 (all residuals are editorials or unindexed) |
| HE | 218 | 46 |
| AJHE | 213 | **157** |
| IJHEM | 2 | 0 |

**Final coverage, 2015-2025 (after Crossref + PubMed + Semantic Scholar + OpenAlex):**

| Journal | Articles | With abstract | % covered |
|---|---|---|---|
| JHE | 1,051 | 963 | 91.6% |
| HE | 1,811 | 1,639 | 90.5% |
| AJHE | 271 | 215 | **79.3%** |
| IJHEM | 238 | 236 | 99.2% |

Coverage is now broadly comparable across the four journals. The AJHE residual (56 missing) breaks down further: 32 are non-substantive items (front matter, editorials, acknowledgments-of-reviewers, errata) that have no abstract by design, and 24 are substantive articles — of which 22 are 2025 papers not yet harvested by OpenAlex. **Substantive AJHE coverage is 90% (215 / 239).** Direct scraping from the Chicago Press journal website can recover the remaining 24 if needed; for the present analysis, the OpenAlex-augmented sample is sufficient.

**Sources contributing AJHE abstracts:**

| Source | n |
|---|---|
| Crossref | 0 |
| PubMed | 25 |
| Semantic Scholar | 33 |
| OpenAlex | 157 |
| Still missing | 56 (32 non-substantive + 24 substantive 2025 unharvested) |

This sequencing matters: a single-source approach would have left AJHE at 9-21% coverage and forced an "AJHE underpowered" caveat throughout. The multi-source pipeline is the standard pattern when working with smaller field journals whose publisher does not deposit abstracts to the central registries.

---

## 2. Classification

### 2.1 Topic classifier (regex)

Eighteen substantive-topic tags assigned by keyword presence in title and abstract (lowercased, word-boundary regex). Tags are non-exclusive; one paper can carry multiple. Keyword list is in `topic_classifier.py`.

| Tag | Sample triggers |
|---|---|
| maternal | maternal, pregnancy, prenatal, postpartum, birthweight |
| child_health | child, children, infant, pediatric |
| mental_health | mental health, depression, anxiety, suicide, opioid |
| covid | covid, sars-cov-2, pandemic |
| drug_pharma | drug, prescription, pharmaceutical, pharmacy |
| (+ 13 others) | |

The topic regex is conservative on methodology terms (DiD, IV, RD show up rarely in titles), so methods-led work is systematically under-detected at the topic level.

### 2.2 Scope and kind classifier (LLM)

Each abstract classified by Claude Sonnet 4.6 on two dimensions:

**Contribution kind** (single best label):
- `new_data` — newly constructed, linked, or digitized dataset
- `new_setting` — first study of a particular policy, country, period, or population
- `new_method` — new estimator, identification strategy, or framework
- `mechanism` — identifies or tests the causal channel/pathway
- `policy_counterfactual` — simulates a non-implemented policy
- `precision_quantification` — sharper or larger-sample estimate of known parameter
- `application` — applies established methods to additional setting
- `descriptive` — describes pattern without causal identification
- `replication` — re-estimates prior finding
- `theoretical` — pure theory without empirical estimation

**Contribution scope** (non-hierarchical labels chosen to avoid value ranking):

| Label | What the paper does |
|---|---|
| **Calibration** | Adds a credible estimate to an established literature. Applies a known method to a setting that fits a known template. Effect is incremental; results often consistent with prior literature. |
| **Identification** | Introduces a credible identifying strategy for a question prior work has measured noisily. The identifying variation (reform, natural experiment, instrument) is the lift. |
| **Reframing** | Opens or reshapes a line of inquiry. Combines causal design with a new question, new data, or new framework. Implications travel beyond the immediate setting. |
| **Foundational** | Becomes the canonical reference for a question for the next decade. Empty in this corpus — see §5.4. |

**Sample size and cost.** 3,371 abstracts classified. Cost: $6.10 (Sonnet 4.6 with prompt caching, ~$0.0018 per classification). Wall time: 932 seconds at concurrency 6-10.

**Confidence distribution (2015-2022 sample):**

| Confidence | Calibration | Identification | Reframing |
|---|---|---|---|
| high | 35% | 26% | 67% |
| medium | 44% | 74% | 33% |
| low | 21% | 0% | 0% |

All low-confidence judgments default to Calibration. This is a conservative-toward-misclassification-downward bias — see §5.1.

**Full Sonnet prompt:** see `llm_classify_contribution_kind_size.py` in the repo. Calibration examples in the system prompt cover one explicit case per scope tier, drawn from health-econ subfields the model could verify independently.

---

## 3. Regression specifications

Sample: 2,493 articles published 2015-2022 across all four field journals (JHE, HE, AJHE, IJHEM) with non-empty abstracts (citation-lag floor of three years). The two smaller journals contribute about 350 articles to the pool; per-journal estimates for AJHE and IJHEM individually are wide (see §5.7), but pooled they sharpen the cross-journal estimate.

Primary specification:

```
log(citations + 1) = β₀ + β₁·scope_dummies + β₂·kind_dummies
                   + journal_FE + year_FE + topic_FE_18
                   + ε
```

Heteroskedasticity-robust (HC1) standard errors. R² = 0.360.

| Variable | Coefficient | 95% CI | p | % premium |
|---|---|---|---|---|
| **Identification** (vs Calibration) | +0.647 | [+0.474, +0.821] | <0.001 | **+91%** |
| **Reframing** (vs Calibration) | +0.816 | [+0.470, +1.163] | <0.001 | **+126%** |
| descriptive (vs application) | −1.737 | [−1.920, −1.555] | <0.001 | −82% |
| theoretical (vs application) | −1.114 | [−1.367, −0.860] | <0.001 | −67% |
| replication (vs application) | −0.918 | [−1.373, −0.462] | <0.001 | −60% |
| new_method (vs application) | −0.662 | [−0.922, −0.402] | <0.001 | −48% |
| new_setting (vs application) | −0.602 | [−0.825, −0.380] | <0.001 | −45% |
| mechanism (vs application) | −0.544 | [−0.791, −0.297] | <0.001 | −42% |
| policy_counterfactual (vs application) | −0.505 | [−0.885, −0.124] | 0.009 | −40% |
| new_data (vs application) | −0.259 | [−0.597, +0.080] | 0.134 | null |
| precision_quantification (vs application) | −0.228 | [−0.511, +0.055] | 0.115 | null |

**Reading.** Scope dominates. Conditional on scope, the *kind* dummies (relative to `application`) are mostly negative — i.e., within a given size class, an application paper is cited as much as or more than the same-size mechanism or new-method paper. This is the opposite of the regex-based finding we initially reported, which was a measurement artifact of the regex catching only papers that used explicit "mechanism" / "channel" language. The LLM broadens the net to capture mechanism *substance*; the premium collapses.

### Robustness

Run on the same sample:

- **Poisson IRR on raw citation counts:** scope effects qualitatively identical; mechanism (kind dummy) remains null after kind controls drop in.
- **Quantile regression at q=0.50, q=0.75:** scope effects of comparable magnitude, attenuated by ~20-30%, suggesting the OLS mean estimates are partly outlier-driven.
- **Top-1% citation trim:** Identification premium falls from +99% to ~+70%; Reframing premium falls from +163% to ~+110%. Sign and significance unchanged.
- **Per-journal subsamples:** JHE-only and HE-only estimates within CI of the pooled estimate, but JHE has tighter precision (more medium+large papers).

### Alternative specifications worth running

- IHS transformation instead of log(x+1)
- Year × topic interactions to absorb topic-specific time trends
- Author-clustered SE (requires DOI-to-author-list join)
- Excluding 2020-2022 (COVID-era acceptance disruption)

These are in the queue, not in this analysis.

---

## 4. Editor-vs-reader filter analysis

For each scope tier, compute (a) share of articles in the journal portfolio, (b) share of citations the journal received attributable to that tier. The ratio (b/a) is the editor-vs-reader gap signature.

All four field journals pooled, 2015-2022, n=2,493:

| Scope | Pub share | Cite share | Ratio |
|---|---|---|---|
| Calibration | 35% | 18% | **0.51x** |
| Identification | 63% | 78% | 1.23x |
| Reframing | 2% | 5% | **2.14x** |

Calibration papers are over-published relative to engagement (ratio = 0.51). Reframing papers are under-published relative to engagement (ratio = 2.14). The Calibration gap is the empirical signature of the "well-executed but not important" cohort.

By journal, scope distribution (post-OpenAlex coverage, n=2,493):

| Journal | Calibration | Identification | Reframing | n |
|---|---|---|---|---|
| JHE | 16% | 79% | 5% | 783 |
| AJHE | 23% | 73% | 5% | 177 |
| HE | 43% | 57% | 0.3% | 1,358 |
| IJHEM | 69% | 31% | 0% | 175 |

JHE and AJHE form an identification-heavy tier (78-84% medium-or-larger), HE is mid-tier, and IJHEM publishes predominantly calibration work. **The earlier appearance of AJHE as a calibration-dominated journal (82% small) was a measurement artifact** of low abstract coverage: most AJHE papers had no abstract at the original Crossref + PubMed stage, and the classifier defaulted them to Calibration. With OpenAlex supplementation lifting AJHE abstract coverage from 21% to 79%, the classifier sees real content and reassigns 70% of those papers to Identification. AJHE's true scope distribution is closer to JHE's than to IJHEM's.

This is itself a methodological lesson: when an abstract-based classifier confronts a journal with poor abstract deposit, the missing-data default cannot be ignored. Multi-source abstract recovery is structurally necessary for cross-journal comparison.

---

## 5. Limitations in detail

### 5.1 LLM-as-judge subjectivity

Claude Sonnet 4.6 produced high-confidence judgments on 25% of abstracts, medium-confidence on 54%, and low-confidence on 5% (all low-confidence routes to Calibration by design). The aggregate distributions are robust; per-paper labels are not infallible.

A reasonable expert reviewer would disagree with the LLM on some borderline cases. Sensitivity to model choice (Sonnet 4.6 vs Sonnet 4.5 vs Opus 4.7), prompt wording (small variations to the rubric), and few-shot example selection should be tested in a follow-on analysis. The current writeup uses one prompt and one model; the magnitude of model-induced variance in classification is unknown.

A targeted way to bound this: hand-code a stratified random subsample (200 abstracts across the three scope tiers) and compare to Sonnet's labels. The agreement rate provides a precision floor and helps identify systematic disagreements.

### 5.2 Abstract ≠ paper

Abstracts compress signal. The classifier reads ~150 words; the underlying paper is 30-50 pages. A paper with a thin abstract and a strong body could be undersold; a paper with strong framing and weaker substance could be oversold. Per-paper validation against full-text or against the expert reviewer would be the natural extension.

### 5.3 Citation as imperfect proxy for importance

Citations measure engagement, not value. A controversial paper accumulates citations for the wrong reasons. Methodologically popular techniques attract citations across subfields. Citation accumulation is monotone in time; 2024 papers have had less time than 2015 papers. Year fixed effects absorb mean time trends, but within-year variance in accumulation rates remains.

Alternative proxies considered:
- **Submission-to-publication latency:** computable from Crossref `created` and `published-print` dates. The signal is dominated by publisher workflow lag (DOI registration vs print issue), not peer-review duration. Not interpretable as we'd want.
- **Editorial effort (referee count, time at desk):** not available from any public source. Would require journal cooperation.
- **Reader engagement at the journal website:** not available.

### 5.4 Field-journal selection

The corpus captures four field journals. Health-economics work also publishes in:

- **General economics:** AER, QJE, JPE, ReStud, Econometrica, JPubE, AEJ:Applied, AEJ:Policy
- **Medicine and policy:** NEJM, JAMA, BMJ, Health Affairs, MMWR

The largest health-econ contributions of the last decade (Oregon Medicaid; Massachusetts mandate; opportunity atlas; COVID interventions) routed to top general or medical journals, not the field journals. This explains why Reframing is rare in our corpus (2% at JHE, ~0% at HE/IJHEM) and Foundational is empty entirely.

The revealed preference we measure is **field-journal editor behavior**, not the field's preference. A reader applying our findings to "where to submit" should understand that the calibration-over-publication pattern is a feature of the field-journal tier specifically; foundational work bypasses it.

### 5.5 Acceptance-to-publication lag

Average submission-to-publication times in top economics journals run 12-24 months (Ellison 2002; Card and DellaVigna 2013, updated estimates). A paper appearing in JHE in 2024 was likely submitted in 2022 and accepted in 2022-2023. Topic and scope distributions in *publications* are a lagged measure of editorial *accept* decisions.

Two implications:
1. Year fixed effects absorb mean publication-year trends but not distributional shifts in the submission pool during specific periods (e.g., COVID-era submission spikes; AI-era submission surges).
2. Effects of the AI workflow on what editors are accepting will not be observable in published-topic distributions for another year or two.

### 5.6 Topic confounds

Identification papers concentrate in higher-citation topic areas (child health, education, LMIC). Mean citations for child-health papers are 30.5 vs the overall pool mean of 26.5. The 18-topic fixed effects absorb the mean topic-citation differences but cannot absorb topic-specific scope-effect interactions. The Identification premium falls from a raw 1.49x to a topic-controlled +99% (+0.69 log points) — i.e., topic mix explains ~30% of the raw premium; the remaining 70% is scope-specific.

### 5.7 Small-sample journals

The two younger field journals are intrinsically smaller. AJHE published 271 articles 2015-2025 (mean 25/year) and IJHEM published 238 (mean 19/year), versus JHE 1,051 (mean 96/year) and HE 1,811 (mean 165/year). After OpenAlex supplementation, AJHE has 215 usable abstracts and IJHEM has 236, but the underlying paper count remains an order of magnitude below JHE and HE.

Per-journal regression estimates for AJHE and IJHEM individually should be read as illustrative; per-journal standard errors are wide. The pooled regression includes AJHE and IJHEM via journal fixed effects (n=2,493), which gains modest precision and matches the article's all-four-journal framing. The earlier JHE+HE-only specification produced near-identical coefficients (+99% Identification, +150% Reframing) within the pooled-spec confidence intervals, indicating that the result is not driven by which journals are pooled.

### 5.8 Framing vs substance (load-bearing)

The classifier cannot fully separate "this paper does identifying work" from "this paper's abstract is written in identifying-work conventions." Empirical evidence on the framing-substance correlation:

- **88%** of papers using "first credibly causal" / "first to" / "novel" framing land in Identification or Reframing.
- **1.5%** of Calibration papers use this framing — authors of incremental work generally do not overclaim.
- **All 124 low-confidence judgments default to Calibration** — vague abstracts get downgraded.

Reading: authors of Calibration work do not generally try to game framing upward. But authors of Identification work who underwrite their abstracts (short, vague, framing-modest) are likely misclassified downward. The main result (Identification premium of +99%) is therefore conservative — papers with substantively identifying work that got downgraded to Calibration in our classification would, if reclassified, *increase* the Identification cell's mean citation count and *decrease* Calibration's.

A clean test would be to take the bottom-decile-abstract-quality Identification candidates (papers we classified Calibration but whose Crossref topic profile looks more like Identification on average) and have human reviewers reclassify them. The fraction of confirmed mis-downgrades bounds the magnitude of the bias.

---

## 6. Reproducibility

All code, raw data pulls, and derived CSVs in this repo. The analysis is one-step reproducible:

```bash
git clone https://github.com/dphdame/journal-topic-shares.git
cd journal-topic-shares
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...
make all
```

**Key files:**

| File | Purpose |
|---|---|
| `fetch_crossref.py` | Pull all 4 journals from Crossref REST API |
| `fetch_pubmed.py` | Supplement missing abstracts via NCBI E-utilities |
| `fetch_semantic_scholar.py` | Fill residual abstract gap |
| `topic_classifier.py` | Regex-based 18-topic tagger |
| `llm_classify_contribution_kind_size.py` | Sonnet-based scope/kind classifier |
| `analyze_size_kind_citations.py` | Editor-vs-reader filter, regressions |
| `data/*.csv` | All derived tables; see `data/README.md` for cell definitions |

**Adding a journal:** Change the ISSN at the top of `fetch_crossref.py`. The same pipeline runs end-to-end.

**ANTHROPIC_API_KEY required** only for the LLM scope/kind classifier. The topic classifier, citation analysis, and regressions run from the cached LLM labels in `data/llm_contribution_size_kind.csv` without an API key.

**Estimated cost to re-run the LLM step:** $6.10 for the full 3,371-abstract corpus at Sonnet 4.6 rates with prompt caching.

---

## References

Card, D., & DellaVigna, S. (2013). Nine facts about top journals in economics. *Journal of Economic Literature*, 51(1), 144-161. https://doi.org/10.1257/jel.51.1.144

Ellison, G. (2002). The slowdown of the economics publishing process. *Journal of Political Economy*, 110(5), 947-993. https://doi.org/10.1086/341868

---

*Maintained alongside the article at* https://tooearlytosay.com/research/methodology/well-executed-but-not-important/. *Issues, alternative specifications, and replication problems welcome via GitHub issues on this repo.*
