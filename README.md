# Journal Topic Shares

Replication package for **["Well-Executed But Not Important: Reading Importance From the Published Record"](https://tooearlytosay.com/research/methodology/well-executed-but-not-important/)** on Too Early To Say.

## What this is

An audit of 2,493 published articles 2015-2022 across four health-economics field journals (JHE, HE, AJHE, IJHEM). Each article is classified on two dimensions: substantive topic (via keyword regex) and contribution scope (via LLM reading the abstract). We then compare what each journal publishes to what the field cites.

## Read the methodology

[`METHODS.md`](METHODS.md) — full methodology and limitations writeup (data acquisition, classifier specs, regression specifications, eight limitations in detail, reproducibility).

## Reproducibility

Required: Python 3.10+, `anthropic` SDK, `pandas`, `requests`, `statsmodels`, `matplotlib`.

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...   # only needed for the LLM scope classifier
```

The data acquisition pipeline pulls fresh from Crossref, PubMed (NCBI E-utilities), Semantic Scholar, and OpenAlex. Re-running the full pipeline on the four field journals takes ~90 minutes; the LLM classification on ~3,400 abstracts adds ~15 minutes at concurrency 6-10 and costs ~$6 with prompt caching.

Other journals can be analyzed by changing the ISSN at the top of the Crossref fetcher.

## Repo layout

```
.
├── README.md                  # this file
├── METHODS.md                 # methodology and limitations writeup
├── LICENSE                    # MIT
├── scripts/                   # data acquisition + classification + analysis
└── data/                      # derived CSVs (shares, regressions, summaries)
                               # raw abstract data is fetched on demand from public APIs
```

## Citation

If you build on this work, please cite the article:

> Cholette, V. (2026, May 26). Well-Executed But Not Important: Reading Importance From the Published Record. Too Early To Say. https://tooearlytosay.com/research/methodology/well-executed-but-not-important/

## License

Code and methodology writeup: MIT. Raw abstract data fetched from Crossref, PubMed, Semantic Scholar, and OpenAlex retains the licensing of those respective sources.
