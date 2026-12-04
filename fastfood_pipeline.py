"""
Customer Satisfaction and Service Experience Analysis in Fast-Food Restaurants
Reproducible analysis pipeline (Python 3.13)

Stages
  1. Load raw CSV (cp1252) and profile it
  2. Clean: column names, store name/address repair, rating parsing,
     text repair, eligibility rules, duplicate removal, review-age parsing
  3. Review-level sentiment with VADER (baseline and domain-adapted lexicon)
  4. Sentiment validation against rating-derived labels (held-out test split)
  5. Aspect detection (dictionary + clause segmentation) and aspect sentiment
  6. Statistical analysis (Spearman, chi-square + Cramer's V, Mann-Whitney,
     logistic regression with store-clustered SEs, store-level Wilson CIs)
  7. Export star-schema CSVs for Power BI and result tables for the report

Usage:  python fastfood_pipeline.py <raw_csv> <output_dir>
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.proportion import proportion_confint
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

RAW, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
POS_T, NEG_T = 0.05, -0.05            # Hutto & Gilbert (2014) thresholds
GENERIC = {"excellent", "good", "neutral", "poor", "terrible"}
MIN_WORDS_DUP = 5                    # shorter texts may legitimately repeat
MIN_STORE_N = 30                     # minimum reviews for store ranking
log = {}

# ---------------------------------------------------------------- 1. LOAD
raw = pd.read_csv(RAW, encoding="cp1252", encoding_errors="replace")
log["raw_rows"], log["raw_cols"] = raw.shape
log["raw_columns"] = list(raw.columns)
df = raw.copy()
df.columns = [c.strip() for c in df.columns]          # 'latitude ' -> 'latitude'
log["missing_by_col"] = df.isna().sum().to_dict()

# --------------------------------------------------------------- 2. CLEAN
# 2a store name: 71 rows carry a corrupted prefix ('���McDonald's')
log["store_name_variants"] = df["store_name"].value_counts().to_dict()
df["store_name"] = "McDonald's"

# 2b address: one address truncated by an encoding failure. The street number
# and name prefix ('2476 Kal...') match the Waikiki restaurant on Kalakaua Ave.
bad_addr = df["store_address"].str.contains("ï¿½", na=False)
log["address_repaired_rows"] = int(bad_addr.sum())
df.loc[bad_addr, "store_address"] = "2476 Kalakaua Ave, Honolulu, HI 96815, United States"

# 2c rating text -> integer 1-5
df["Rating"] = df["rating"].str.extract(r"(\d)").astype(int)
log["rating_parse_failures"] = int(df["Rating"].isna().sum())

# 2d text repair: remove mojibake left by emoji that were lost before release
#     (a lost UTF-8 character appears as runs of 'ï¿½'). Runs inside a contraction
#     (didn?t, it?s, I?ve) are restored to an apostrophe so VADER can apply its
#     negation rules; all other runs are replaced by a space.
RUN = r"(?:ï¿½|ï¿|ï|�)+"
CONTRACTION = re.compile(r"(?<=[A-Za-z])" + RUN + r"(?=(?:t|s|ve|m|ll|re|d)\b)")
MOJI = re.compile(RUN)
df["review_raw"] = df["review"].fillna("")
log["reviews_with_mojibake"] = int(df["review_raw"].str.contains(MOJI).sum())
log["contractions_restored"] = int(df["review_raw"].str.count(CONTRACTION).sum())
df["ReviewText"] = (df["review_raw"].str.replace(CONTRACTION, "'", regex=True)
                    .str.replace(MOJI, " ", regex=True)
                    .str.replace(r"\s+", " ", regex=True).str.strip())
df["WordCount"] = df["ReviewText"].str.split().str.len().fillna(0).astype(int)

# 2e duplicate removal: identical store + review age + rating + text (>=5 words)
key = ["store_address", "review_time", "Rating", "ReviewText"]
dup = df.duplicated(subset=key, keep="first") & (df["WordCount"] >= MIN_WORDS_DUP)
log["duplicates_removed"] = int(dup.sum())
df = df.loc[~dup].copy()
log["analysis_rows"] = len(df)

# 2f text eligibility: non-empty and not a generic one-word label
norm = df["ReviewText"].str.lower().str.strip(" .!")
df["TextEligible"] = (df["WordCount"] > 0) & (~norm.isin(GENERIC))
log["generic_only"] = int((norm.isin(GENERIC)).sum())
log["eligible_text"] = int(df["TextEligible"].sum())

# 2g satisfaction groups (rating-based)
df["SatisfactionGroup"] = pd.cut(df["Rating"], [0, 2, 3, 5],
                                 labels=["Low", "Neutral", "High"]).astype(str)

# 2h relative review age -> approximate months (ordinal, not a calendar date)
UNIT = {"hour": 0, "day": 1 / 30, "week": 0.25, "month": 1, "year": 12}
def age_months(s):
    m = re.match(r"(a|an|\d+)\s+(hour|day|week|month|year)s?\s+ago", str(s))
    if not m:
        return np.nan
    n = 1 if m.group(1) in ("a", "an") else int(m.group(1))
    return n * UNIT[m.group(2)]
df["ReviewAgeMonths"] = df["review_time"].map(age_months).round(2)
df["ReviewAgeBand"] = pd.cut(df["ReviewAgeMonths"], [-1, 11.99, 24, 48, 72, 200],
                             labels=["< 1 year", "1-2 years", "3-4 years",
                                     "5-6 years", "7+ years"]).astype(str)

# 2i store dimension
stores = (df.groupby("store_address")
          .agg(latitude=("latitude", "first"), longitude=("longitude", "first"))
          .reset_index())
stores["StoreID"] = ["S%02d" % (i + 1) for i in range(len(stores))]
parts = stores["store_address"].str.split(", ")
stores["City"] = parts.str[-3]
stores["State"] = parts.str[-2].str.split().str[0]
stores["StoreLabel"] = stores["City"] + " - " + parts.str[0].str.slice(0, 28)
# the Honolulu store has no coordinates in the source; leave blank (not imputed)
df = df.merge(stores[["store_address", "StoreID"]], on="store_address")

# ------------------------------------------------------- 3. VADER SENTIMENT
base = SentimentIntensityAnalyzer()
adapt = SentimentIntensityAnalyzer()
# Domain lexicon: restaurant terms absent from VADER's general lexicon.
# Valences on VADER's -4..+4 scale, set conservatively below core terms.
DOMAIN = {
    # speed
    "slow": -1.5, "slowest": -2.0, "fast": 1.2, "quick": 1.2, "quickly": 1.0,
    "prompt": 1.2, "promptly": 1.2, "speedy": 1.4, "forever": -1.5,
    "longwait": -1.8,
    # food
    "cold": -1.2, "stale": -1.8, "soggy": -1.6, "burnt": -1.6, "burned": -1.4,
    "undercooked": -1.8, "overcooked": -1.5, "raw": -1.2, "greasy": -1.0,
    "bland": -1.2, "inedible": -2.2, "tasty": 2.0, "crispy": 1.0,
    # staff / order accuracy
    "polite": 1.8, "courteous": 1.8, "attentive": 1.6, "forgot": -1.3,
    "forgotten": -1.3, "incorrect": -1.5,
    # price
    "overpriced": -1.8, "pricey": -0.8, "expensive": -0.8, "affordable": 1.2,
    # cleanliness / atmosphere
    "filthy": -2.3, "sticky": -1.2, "smelly": -1.6, "spotless": 2.0,
    "crowded": -0.8, "cozy": 1.5,
}
adapt.lexicon.update(DOMAIN)
PHRASES = [(re.compile(r"\blong (wait|line|lines|queue)s?\b", re.I), "longwait"),
           (re.compile(r"\btook (so |too |very )?long\b", re.I), "took forever"),
           (re.compile(r"\bwait(ed)? (for )?(over |about |almost )?\d+ ?(min|mins|minutes)\b", re.I), "longwait")]
def prep(t):
    for p, r_ in PHRASES:
        t = p.sub(r_, t)
    return t
def label(c):
    return "Positive" if c >= POS_T else ("Negative" if c <= NEG_T else "Neutral")

el = df["TextEligible"]
df.loc[el, "CompoundBase"] = df.loc[el, "ReviewText"].map(lambda t: base.polarity_scores(t)["compound"])
df.loc[el, "Compound"] = df.loc[el, "ReviewText"].map(lambda t: adapt.polarity_scores(prep(t))["compound"])
df.loc[el, "SentimentBase"] = df.loc[el, "CompoundBase"].map(label)
df.loc[el, "Sentiment"] = df.loc[el, "Compound"].map(label)
proxy = {"Low": "Negative", "Neutral": "Neutral", "High": "Positive"}
df["RatingProxyLabel"] = df["SatisfactionGroup"].map(proxy)
df.loc[el, "RatingSentimentAgreement"] = np.where(
    df.loc[el, "Sentiment"] == df.loc[el, "RatingProxyLabel"], "Agree",
    np.where((df.loc[el, "Sentiment"] == "Positive") & (df.loc[el, "SatisfactionGroup"] == "Low"),
             "Positive text / low rating",
             np.where((df.loc[el, "Sentiment"] == "Negative") & (df.loc[el, "SatisfactionGroup"] == "High"),
                      "Negative text / high rating", "Other disagreement")))

# ------------------------------------------------ 4. SENTIMENT VALIDATION
E = df.loc[el].copy()
dev, test = train_test_split(E, test_size=0.8, random_state=SEED,
                             stratify=E["SatisfactionGroup"])
log["dev_n"], log["test_n"] = len(dev), len(test)
LABS = ["Negative", "Neutral", "Positive"]
val_rows = []
for name, col in [("VADER baseline", "SentimentBase"), ("VADER domain-adapted", "Sentiment")]:
    y, yhat = test["RatingProxyLabel"], test[col]
    p, r_, f, s = precision_recall_fscore_support(y, yhat, labels=LABS, zero_division=0)
    b = test[test["SatisfactionGroup"] != "Neutral"]
    bin_f1 = f1_score(b["RatingProxyLabel"], b[col], labels=["Negative", "Positive"], average="macro")
    val_rows.append({"Model": name, "Accuracy": accuracy_score(y, yhat),
                     "Macro F1": f1_score(y, yhat, labels=LABS, average="macro"),
                     "Cohen kappa": cohen_kappa_score(y, yhat),
                     "Binary macro F1 (excl. 3-star)": bin_f1,
                     **{f"{l} P": p[i] for i, l in enumerate(LABS)},
                     **{f"{l} R": r_[i] for i, l in enumerate(LABS)},
                     **{f"{l} F1": f[i] for i, l in enumerate(LABS)}})
    if col == "Sentiment":
        cm = pd.DataFrame(confusion_matrix(y, yhat, labels=LABS), index=LABS, columns=LABS)
        cm.to_csv(OUT / "tab_confusion_test.csv")
pd.DataFrame(val_rows).to_csv(OUT / "tab_sentiment_validation.csv", index=False)

rho, p_rho = stats.spearmanr(E["Rating"], E["Compound"])
z = np.arctanh(rho); se = 1 / np.sqrt(len(E) - 3)
rho_base, _ = stats.spearmanr(E["Rating"], E["CompoundBase"])
log["spearman"] = {"rho": rho, "p": p_rho, "n": len(E), "ci_low": np.tanh(z - 1.96 * se),
                   "ci_high": np.tanh(z + 1.96 * se), "rho_baseline": rho_base}
cross = pd.crosstab(E["SatisfactionGroup"], E["Sentiment"])
cross.to_csv(OUT / "tab_rating_by_sentiment.csv")
E.groupby("Rating")["Compound"].describe().to_csv(OUT / "tab_compound_by_star.csv")

# ----------------------------------------------- 5. ASPECT CLASSIFICATION
ASPECTS = {
    "Food Quality": r"\b(food|burgers?|fries|fry|nuggets?|mcnuggets?|chicken|sandwich(es)?|big ?mac|mcflurry|ice ?cream|coffee|drinks?|soda|shakes?|breakfast|meals?|tast(e|es|ed|y)|flavou?r|fresh|stale|soggy|burnt|burned|undercooked|overcooked|cold food|delicious|tasty|quality|hash ?browns?|mcmuffin|cheeseburgers?|patty|bun|sauce|salad|pies?)\b",
    "Staff/Service": r"\b(staff|employees?|workers?|cashiers?|managers?|crew|attendants?|rude|friendly|polite|courteous|helpful|attitude|disrespectful|unprofessional|ignored|greet(ed|ing)?|smil(e|ed|ing)|customer service|wrong order|order (was|is) wrong|got (my|the|our) order wrong|missing|forgot|forgotten)\b|(?<!fast )(?<!quick )(?<!slow )\bservice\b",
    "Service Speed": r"\b(fast|quick|quickly|slow|slowly|wait(ed|ing)?|longwait|lines?|queue|forever|took (so |too |very )?long|minutes|mins|speedy|prompt(ly)?|efficient|delay(ed|s)?|fast service|quick service|slow service)\b",
    "Price/Value": r"\b(prices?|priced|pricey|expensive|overpriced|cheap(er|est)?|value|worth|money|dollars?|deals?|afford(able)?|charged?|refund(ed)?|coupons?|costs?|costly)\b|\$\d+",
    "Cleanliness": r"\b(clean(ed|er|est|liness)?|dirty|filthy|messy|mess|sticky|smell(s|y|ed)?|bathrooms?|restrooms?|toilets?|hygien(e|ic)|unsanitary|sanitary|trash|garbage|floors?|flies|roach(es)?|cockroach(es)?|bugs?)\b",
    "Atmosphere": r"\b(atmosphere|ambi(a|e)nce|environment|seating|seats?|booths?|tables?|music|nois(e|y)|loud|crowded|cozy|comfortable|decor|play ?(area|place|ground)|playplace|parking|vibe|wifi|wi-fi|spacious|security|safe|unsafe|sketchy)\b",
}
EXCLUDE = {"Price/Value": re.compile(r"\bat all costs?\b", re.I)}
APAT = {k: re.compile(v, re.I) for k, v in ASPECTS.items()}
SPLIT = re.compile(r"[.!?;\n]+|,|\b(?:but|however|although|though|except|yet)\b", re.I)

rows = []
for rid, txt in df.loc[el, ["reviewer_id", "ReviewText"]].itertuples(index=False):
    t = prep(txt)
    clauses = [c.strip() for c in SPLIT.split(t) if c and len(c.strip()) > 1]
    for asp, pat in APAT.items():
        hits = []
        for c in clauses:
            cc = EXCLUDE[asp].sub("", c) if asp in EXCLUDE else c
            if pat.search(cc):
                hits.append((c, adapt.polarity_scores(c)["compound"]))
        if not hits:
            continue
        scores = [h[1] for h in hits]
        mean = float(np.mean(scores))
        if any(s >= POS_T for s in scores) and any(s <= NEG_T for s in scores):
            lab = "Mixed"
        else:
            lab = label(mean)
        rows.append({"reviewer_id": rid, "Aspect": asp, "AspectSentiment": lab,
                     "AspectScore": round(mean, 4), "ClauseMentions": len(hits),
                     "EvidenceSnippet": " | ".join(h[0] for h in hits)[:300]})
RA = pd.DataFrame(rows)
log["aspect_rows"] = len(RA)
log["reviews_with_aspect"] = int(RA["reviewer_id"].nunique())
log["coverage_pct"] = RA["reviewer_id"].nunique() / el.sum()

ORDER = list(ASPECTS)
neg = RA[RA.AspectSentiment == "Negative"].pivot_table(index="reviewer_id", columns="Aspect", values="AspectScore", aggfunc="size")
pos = RA[RA.AspectSentiment == "Positive"].pivot_table(index="reviewer_id", columns="Aspect", values="AspectScore", aggfunc="size")
men = RA.pivot_table(index="reviewer_id", columns="Aspect", values="AspectScore", aggfunc="size")
def flags(tab, prefix):
    t = tab.reindex(columns=ORDER).notna().astype(int)
    t.columns = [prefix + re.sub(r"\W", "", c) for c in ORDER]
    return t
E = df.loc[el].set_index("reviewer_id")
E = E.join(flags(neg, "Neg_")).join(flags(pos, "Pos_")).join(flags(men, "Men_")).fillna(
    {c: 0 for c in [p + re.sub(r"\W", "", a) for p in ("Neg_", "Pos_", "Men_") for a in ORDER]})
NEGC = ["Neg_" + re.sub(r"\W", "", a) for a in ORDER]
POSC = ["Pos_" + re.sub(r"\W", "", a) for a in ORDER]
MENC = ["Men_" + re.sub(r"\W", "", a) for a in ORDER]

# aspect summary
summ = []
for a, nc, pc, mc in zip(ORDER, NEGC, POSC, MENC):
    sub = RA[RA.Aspect == a]
    m = len(sub)
    vc = sub.AspectSentiment.value_counts()
    summ.append({"Aspect": a, "Mentions": m, "Mention rate %": 100 * m / el.sum(),
                 "Positive": vc.get("Positive", 0), "Neutral": vc.get("Neutral", 0),
                 "Negative": vc.get("Negative", 0), "Mixed": vc.get("Mixed", 0),
                 "Negative rate %": 100 * vc.get("Negative", 0) / m,
                 "Net sentiment %": 100 * (vc.get("Positive", 0) - vc.get("Negative", 0)) / m,
                 "Mean rating | negative": E.loc[E[nc] == 1, "Rating"].mean(),
                 "Mean rating | positive": E.loc[E[pc] == 1, "Rating"].mean(),
                 "Mean rating | not negative": E.loc[E[nc] == 0, "Rating"].mean()})
summ = pd.DataFrame(summ)
summ["Impact gap (stars)"] = summ["Mean rating | not negative"] - summ["Mean rating | negative"]
# Priority score: expected star-points lost per 100 eligible reviews
#   = (negative mentions / eligible reviews x 100) x impact gap
summ["Negative share of reviews %"] = 100 * summ["Negative"] / el.sum()
summ["Priority score"] = summ["Negative share of reviews %"] * summ["Impact gap (stars)"]
summ.to_csv(OUT / "tab_aspect_summary.csv", index=False)

co = pd.DataFrame(0, index=ORDER, columns=ORDER)
mm = E[MENC].values
for i in range(6):
    for j in range(6):
        co.iloc[i, j] = int(((mm[:, i] == 1) & (mm[:, j] == 1)).sum())
co.to_csv(OUT / "tab_aspect_cooccurrence.csv")

# ----------------------------------------------------------- 6. STATISTICS
def cramers_v(tab):
    chi2, p, dof, exp = stats.chi2_contingency(tab, correction=False)
    n = tab.values.sum(); k = min(tab.shape) - 1
    return chi2, p, dof, np.sqrt(chi2 / (n * k)), (exp < 5).sum()

chi_rows = []
for a, nc, mc in zip(ORDER, NEGC, MENC):
    for kind, col in [("Negative mention", nc), ("Any mention", mc)]:
        tab = pd.crosstab(E[col], E["SatisfactionGroup"])[["Low", "Neutral", "High"]]
        chi2, p, dof, v, low = cramers_v(tab)
        low_rate_yes = 100 * tab.loc[1, "Low"] / tab.loc[1].sum()
        low_rate_no = 100 * tab.loc[0, "Low"] / tab.loc[0].sum()
        chi_rows.append({"Aspect": a, "Indicator": kind, "n": int(tab.values.sum()),
                         "chi2": chi2, "df": dof, "p": p, "p_bonf": min(1, p * 12),
                         "Cramers V": v, "Cells exp<5": int(low),
                         "Low-sat % if present": low_rate_yes, "Low-sat % if absent": low_rate_no})
pd.DataFrame(chi_rows).to_csv(OUT / "tab_chisquare.csv", index=False)

mw_rows = []
for a, nc in zip(ORDER, NEGC):
    x1, x0 = E.loc[E[nc] == 1, "Rating"], E.loc[E[nc] == 0, "Rating"]
    U, p = stats.mannwhitneyu(x1, x0, alternative="two-sided")
    r_rb = 1 - 2 * U / (len(x1) * len(x0))        # rank-biserial (positive => lower ratings when negative)
    mw_rows.append({"Aspect": a, "n negative": len(x1), "Median rating | negative": x1.median(),
                    "Median rating | other": x0.median(), "U": U, "p": p, "Rank-biserial r": r_rb})
pd.DataFrame(mw_rows).to_csv(OUT / "tab_mannwhitney.csv", index=False)

# logistic regression: P(low satisfaction) ~ negative + positive aspect flags + log length
E["LowSat"] = (E["Rating"] <= 2).astype(int)
E["LogWords"] = np.log1p(E["WordCount"])
X = sm.add_constant(E[NEGC + POSC + ["LogWords"]].astype(float))
y = E["LowSat"]
groups = E["StoreID"].astype("category").cat.codes
fit = sm.Logit(y, X).fit(disp=0, cov_type="cluster", cov_kwds={"groups": groups})
ci = fit.conf_int()
lr = pd.DataFrame({"Variable": X.columns, "Coef": fit.params.values, "SE (cluster)": fit.bse.values,
                   "Odds ratio": np.exp(fit.params.values), "OR 95% CI low": np.exp(ci[0].values),
                   "OR 95% CI high": np.exp(ci[1].values), "p": fit.pvalues.values})
lr.to_csv(OUT / "tab_logit.csv", index=False)
vif = pd.DataFrame({"Variable": X.columns[1:],
                    "VIF": [variance_inflation_factor(X.values, i) for i in range(1, X.shape[1])]})
vif.to_csv(OUT / "tab_vif.csv", index=False)
aucs = []
for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
    m = LogisticRegression(max_iter=1000).fit(X.iloc[tr, 1:], y.iloc[tr])
    aucs.append(roc_auc_score(y.iloc[te], m.predict_proba(X.iloc[te, 1:])[:, 1]))
# comparison model: VADER compound only
aucs_c = []
Xc = E[["Compound"]]
for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xc, y):
    m = LogisticRegression(max_iter=1000).fit(Xc.iloc[tr], y.iloc[tr])
    aucs_c.append(roc_auc_score(y.iloc[te], m.predict_proba(Xc.iloc[te])[:, 1]))
log["logit"] = {"n": int(fit.nobs), "events": int(y.sum()), "pseudo_r2": fit.prsquared,
                "llr_p": float(fit.llr_pvalue), "cv_auc_mean": float(np.mean(aucs)),
                "cv_auc_sd": float(np.std(aucs)), "cv_auc_compound_only": float(np.mean(aucs_c)),
                "max_vif": float(vif["VIF"].max())}

# store-level comparison (all analysis rows, not only text-eligible)
st = df.groupby("StoreID").agg(Reviews=("Rating", "size"), MeanRating=("Rating", "mean"),
                               SD=("Rating", "std"), Low=("Rating", lambda s: (s <= 2).sum()))
ci_lo, ci_hi = proportion_confint(st["Low"], st["Reviews"], alpha=0.05, method="wilson")
st["Low-sat %"] = 100 * st["Low"] / st["Reviews"]
st["Wilson low"], st["Wilson high"] = 100 * ci_lo, 100 * ci_hi
negshare = (RA[RA.AspectSentiment == "Negative"].merge(df[["reviewer_id", "StoreID"]], on="reviewer_id")
            .groupby(["StoreID", "Aspect"]).size().unstack(fill_value=0))
st["Top negative aspect"] = negshare.idxmax(axis=1)
st = st.join(stores.set_index("StoreID")[["StoreLabel", "City", "State", "store_address"]])
st["Ranked"] = st["Reviews"] >= MIN_STORE_N
st.sort_values("MeanRating", ascending=False).to_csv(OUT / "tab_stores.csv")
big = st[st.Ranked].index
H, p_kw = stats.kruskal(*[df.loc[df.StoreID == s, "Rating"] for s in big])
k = len(big); n_kw = int(df.StoreID.isin(big).sum())
log["kruskal"] = {"H": H, "p": p_kw, "k": k, "n": n_kw, "epsilon_sq": (H - k + 1) / (n_kw - k)}

age = df.groupby("ReviewAgeBand").agg(Reviews=("Rating", "size"), MeanRating=("Rating", "mean"),
                                     LowPct=("Rating", lambda s: 100 * (s <= 2).mean()))
age.to_csv(OUT / "tab_age_band.csv")
r_age, p_age = stats.spearmanr(df["ReviewAgeMonths"], df["Rating"], nan_policy="omit")
log["age_spearman"] = {"rho": r_age, "p": p_age}

# descriptive tables
desc = df["Rating"].value_counts().sort_index().rename("Reviews").to_frame()
desc["%"] = 100 * desc["Reviews"] / desc["Reviews"].sum()
desc.to_csv(OUT / "tab_rating_distribution.csv")
log["mean_rating"], log["sd_rating"], log["median_rating"] = df["Rating"].mean(), df["Rating"].std(), df["Rating"].median()
log["sat_groups"] = df["SatisfactionGroup"].value_counts().to_dict()
log["sentiment_counts"] = E["Sentiment"].value_counts().to_dict()
log["sentiment_base_counts"] = E["SentimentBase"].value_counts().to_dict()
log["agreement_counts"] = E["RatingSentimentAgreement"].value_counts().to_dict()
log["mean_words_eligible"] = float(E["WordCount"].mean())
log["median_words_eligible"] = float(E["WordCount"].median())

# ------------------------------------------------------- 7. EXPORT (Power BI)
fact = df[["reviewer_id", "StoreID", "Rating", "SatisfactionGroup", "TextEligible", "WordCount",
           "review_time", "ReviewAgeMonths", "ReviewAgeBand", "Compound", "Sentiment",
           "RatingSentimentAgreement", "ReviewText"]].rename(columns={"reviewer_id": "ReviewID",
                                                                      "review_time": "ReviewAge"})
fact["ReviewText"] = fact["ReviewText"].str.slice(0, 500)
fact.to_csv(OUT / "FactReviews.csv", index=False, encoding="utf-8-sig")
stores.rename(columns={"store_address": "StoreAddress", "latitude": "Latitude", "longitude": "Longitude"})[
    ["StoreID", "StoreLabel", "StoreAddress", "City", "State", "Latitude", "Longitude"]].to_csv(
    OUT / "DimStore.csv", index=False, encoding="utf-8-sig")
RA.rename(columns={"reviewer_id": "ReviewID"}).to_csv(OUT / "BridgeReviewAspect.csv", index=False, encoding="utf-8-sig")
pd.DataFrame({"Aspect": ORDER, "AspectOrder": range(1, 7),
              "SERVQUAL/DINESERV link": ["Product quality (DINESERV)", "Assurance, empathy, reliability",
                                         "Responsiveness", "Perceived value", "Tangibles", "Tangibles"]}).to_csv(
    OUT / "DimAspect.csv", index=False, encoding="utf-8-sig")
lr_out = lr[lr.Variable.str.startswith(("Neg_", "Pos_"))].copy()
lr_out["Aspect"] = lr_out.Variable.str[4:].map({re.sub(r"\W", "", a): a for a in ORDER})
lr_out["Indicator"] = np.where(lr_out.Variable.str.startswith("Neg_"), "Negative mention", "Positive mention")
lr_out[["Aspect", "Indicator", "Odds ratio", "OR 95% CI low", "OR 95% CI high", "p"]].to_csv(
    OUT / "StatOddsRatios.csv", index=False, encoding="utf-8-sig")

# stratified sample of 200 eligible reviews for manual annotation (blank label columns)
pool = df.loc[el]
idx = []
for _, g in pool.groupby(["SatisfactionGroup", "Sentiment"]):
    idx += list(g.sample(min(len(g), 23), random_state=SEED).index)
samp = pool.loc[idx].sample(n=min(200, len(idx)), random_state=SEED)
asp_auto = RA.groupby("reviewer_id")["Aspect"].apply(lambda s: "; ".join(sorted(set(s))))
samp = samp.assign(AutoAspects=samp["reviewer_id"].map(asp_auto).fillna(""))
samp[["reviewer_id", "Rating", "ReviewText", "Sentiment", "AutoAspects"]].assign(
    HumanSentiment="", HumanAspects="", Notes="").to_csv(
    OUT / "validation_sample_200.csv", index=False, encoding="utf-8-sig")

json.dump(log, open(OUT / "pipeline_log.json", "w"), indent=2, default=float)
E.reset_index().to_pickle(OUT / "_eligible_with_flags.pkl")
print(json.dumps(log, indent=2, default=float))
