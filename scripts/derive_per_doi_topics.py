"""
Derive per-DOI topic flags by re-applying the TOPIC_KEYWORDS regex from
run_three_analyses.py to merged_abstracts_all_journals.csv (title + abstract).

Writes data/journal_topic_shares/topic_flags_per_article.csv:
  doi, journal_short, year, t_<topic1>, t_<topic2>, ...
"""
import re
import pandas as pd
from pathlib import Path

BASE = Path("/Users/victoriaperez/Library/CloudStorage/GoogleDrive-victoriaeperez@gmail.com/My Drive/Projects/TooEarly/data/journal_topic_shares")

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

COMPILED = {topic: [re.compile(p, re.IGNORECASE) for p in pats]
            for topic, pats in TOPIC_KEYWORDS.items()}


def flag_text(text):
    flags = {}
    for topic, pats in COMPILED.items():
        hit = 0
        if text:
            for p in pats:
                if p.search(text):
                    hit = 1
                    break
        flags[f"t_{topic}"] = hit
    return flags


def main():
    df = pd.read_csv(BASE / "merged_abstracts_all_journals.csv")
    df["abstract_text"] = df["abstract_text"].fillna("")
    df["title"] = df["title"].fillna("")
    rows = []
    for _, row in df.iterrows():
        text = (row["title"] + " " + row["abstract_text"]).strip()
        flags = flag_text(text)
        out = {"doi": row["doi"], "journal_short": row["journal_short"], "year": row["year"]}
        out.update(flags)
        rows.append(out)
    out_df = pd.DataFrame(rows)
    out_df.to_csv(BASE / "topic_flags_per_article.csv", index=False)
    print(f"Wrote topic_flags_per_article.csv ({len(out_df)} rows)")
    # summary
    for c in [c for c in out_df.columns if c.startswith("t_")]:
        print(f"  {c}: {out_df[c].sum()}")


if __name__ == "__main__":
    main()
