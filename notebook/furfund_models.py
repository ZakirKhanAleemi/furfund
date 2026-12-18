# %% [markdown]
# # FurFund: models behind a low-cost fundraising system for PetFinder.my
#
# This notebook trains and validates the two models that run inside the FurFund web app.
#
# **1. Long-stay risk model.** Predicts whether a listed pet will still be waiting after 100 days
# (AdoptionSpeed = 4 in the PetFinder.my Adoption Prediction data). The app uses it to pick which
# pets go on the "Sponsor a long-stayer" wall and to set each pet's monthly care goal.
#
# **2. Listing coach (premium feature).** The same model family scores a draft listing and shows the
# rescuer which changes they control (more photos, a video, a longer description, vaccination,
# fee) move the predicted adoption speed the most. Rescuers pay what they want (default RM5) for
# the full report; the money goes to PetFinder.my.
#
# Both models are small gradient-boosted trees exported to JSON and evaluated **in the browser**,
# so inference costs nothing to host.
#
# Validation is grouped by `RescuerID`: the same rescuer never appears in both train and validation
# folds, because the app will mostly score rescuers it has not seen.

# %%
import glob, json, os, re, warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (cohen_kappa_score, roc_auc_score, brier_score_loss,
                             log_loss, mean_squared_error)
from sklearn.model_selection import StratifiedGroupKFold, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.calibration import calibration_curve
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")
SEED = 42
INPUT = os.environ.get("PF_INPUT", "/kaggle/input")
OUT = os.environ.get("PF_OUT", "/kaggle/working")
os.makedirs(OUT, exist_ok=True)


def find(*parts):
    # shallow search only: the image folders hold ~170k files, so no recursive glob
    for depth in range(4):
        hits = sorted(glob.glob(os.path.join(INPUT, *(["*"] * depth), *parts)))
        if hits:
            return hits[0]
    raise FileNotFoundError(os.path.join(*parts))


adopt_csv = find("petfinder-adoption-prediction", "train", "train.csv")
paw_csv = find("petfinder-pawpularity-score", "train.csv")
adopt_root = os.path.dirname(os.path.dirname(adopt_csv))
print(adopt_csv, paw_csv, sep="\n")

# %% [markdown]
# ## 1. Data

# %%
df = pd.read_csv(adopt_csv)
print(df.shape)
print(df.AdoptionSpeed.value_counts(normalize=True).sort_index().round(3))
df["long_stay"] = (df.AdoptionSpeed == 4).astype(int)
print("long-stay rate:", round(df.long_stay.mean(), 3))

# %% [markdown]
# ### Sentiment metadata
# Each listing has a sentiment JSON with a document score and magnitude. Missing files get NaN,
# which LightGBM handles natively.

# %%
def sentiment(pid):
    path = os.path.join(adopt_root, "train_sentiment", f"{pid}.json")
    if not os.path.exists(path):
        return np.nan, np.nan
    d = json.load(open(path, encoding="utf-8")).get("documentSentiment", {})
    return d.get("score", np.nan), d.get("magnitude", np.nan)


sent = np.array([sentiment(p) for p in df.PetID])
df["sent_score"], df["sent_mag"] = sent[:, 0], sent[:, 1]

# %% [markdown]
# ## 2. Features
# Only fields a rescuer types into a listing form, so the browser app can build the same vector.
# `rescuer_listings` (how many pets this rescuer has listed) is known to the platform at listing time.

# %%
desc = df.Description.fillna("").astype(str)
df["desc_len"] = desc.str.len()
CJK = re.compile(r"[\u4e00-\u9fff]")
CJK_PUNCT = re.compile(r"[\u3000-\u303f\uff00-\uffef]")


def word_count(t):
    # Chinese has no spaces, so two Chinese characters count as one word (the app does the same)
    cjk = len(CJK.findall(t))
    return len(CJK_PUNCT.sub(" ", CJK.sub(" ", t)).split()) + (cjk + 1) // 2


df["desc_words"] = desc.map(word_count)
df["has_name"] = df.Name.fillna("").astype(str).str.strip().ne("").astype(int)
df["pure_breed"] = (df.Breed2 == 0).astype(int)
df["free"] = (df.Fee == 0).astype(int)
df["rescuer_listings"] = df.groupby("RescuerID").PetID.transform("count")

FEATURES = ["Type", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3",
            "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health",
            "Quantity", "Fee", "State", "VideoAmt", "PhotoAmt", "desc_len", "desc_words",
            "has_name", "pure_breed", "free", "rescuer_listings", "sent_score", "sent_mag"]
CATEG = ["Breed1", "Breed2", "State", "Color1"]
# What a rescuer can change before publishing; the coach only suggests these.
ACTIONABLE = {"PhotoAmt": [3, 5, 8], "VideoAmt": [1], "desc_words": [60, 120],
              "Vaccinated": [1], "Dewormed": [1], "Sterilized": [1], "Fee": [0]}
# Health fields stay in the what-if table so the confounding is visible, but the app never
# coaches them: in v1 "Sterilized -> 1" raised predicted risk (older animals are the sterilized ones).
COACHED = ["PhotoAmt", "VideoAmt", "desc_words", "Fee"]
X, y_cls, y_ord, groups = df[FEATURES], df.long_stay.values, df.AdoptionSpeed.values, df.RescuerID.values

# %% [markdown]
# ## 3. Validation scheme
# Five folds of `StratifiedGroupKFold` on the long-stay label, grouped by rescuer.

# %%
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
folds = list(cv.split(X, y_cls, groups))
for i, (tr, va) in enumerate(folds):
    assert not set(groups[tr]) & set(groups[va])
print([len(va) for _, va in folds])

# %% [markdown]
# ### 3b. Description text score (stacked, leak-free)
# A TF-IDF + logistic regression model reads the description and outputs a long-stay score. The
# vocabulary, IDF weights and coefficients are small enough to ship to the browser, so the app can
# compute the same score as the rescuer types.
#
# To keep validation honest the score is stacked **without leakage**: inside each outer fold, the
# training rows get scores from an inner grouped 5-fold split of that fold only, and the validation
# rows get scores from a text model fitted on the whole training part. The text model never sees the
# rows it scores.

# %%
TOKEN = r"(?u)\b\w\w+\b"  # sklearn default; the JS port matches runs of 2+ word characters
CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")


def cjk_bigrams(t):
    # Chinese has no spaces, so a run of Chinese characters is split into overlapping pairs
    # (the app's text score does the same before matching words)
    return CJK_RUN.sub(lambda m: " " + " ".join(m.group()[i:i + 2] for i in range(max(len(m.group()) - 1, 1))) + " ", t)


desc_tok = desc.map(cjk_bigrams)


def fit_text(idx):
    vec = TfidfVectorizer(lowercase=True, token_pattern=TOKEN, min_df=5, max_features=3000,
                          sublinear_tf=True, norm="l2", dtype=np.float64)
    Z = vec.fit_transform(desc_tok.iloc[idx])
    lr = LogisticRegression(C=1.0, max_iter=3000).fit(Z, y_cls[idx])
    return vec, lr


def text_score(model, idx):
    vec, lr = model
    return lr.decision_function(vec.transform(desc_tok.iloc[idx]))


def inner_oof(idx):
    out = np.zeros(len(idx))
    for itr, iva in GroupKFold(5).split(idx, groups=groups[idx]):
        out[iva] = text_score(fit_text(idx[itr]), idx[iva])
    return out


TEXT_FOLD = []           # per outer fold: (train-row scores, validation-row scores)
oof_text = np.zeros(len(y_cls))
for tr, va in folds:
    tr_s = inner_oof(tr)
    va_s = text_score(fit_text(tr), va)
    TEXT_FOLD.append((tr_s, va_s))
    oof_text[va] = va_s
print("text-only AUC (grouped CV):", round(roc_auc_score(y_cls, oof_text), 4))
X_full = X.copy()
X_full["text_score"] = inner_oof(np.arange(len(y_cls)))   # for the final model's training rows
TEXT_MODEL = fit_text(np.arange(len(y_cls)))              # what the browser uses at listing time
FEATURES_T = FEATURES + ["text_score"]

# %% [markdown]
# ## 4. Baselines and the long-stay model

# %%
LGB_BIN = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_child_samples=30,
               feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
               verbose=-1, seed=SEED)


def oof_lgb(params, y, rounds=2000, with_text=True):
    oof, iters = np.zeros(len(y)), []
    for k, (tr, va) in enumerate(folds):
        Xtr, Xva = X.iloc[tr].copy(), X.iloc[va].copy()
        if with_text:
            Xtr["text_score"], Xva["text_score"] = TEXT_FOLD[k]
        dtr = lgb.Dataset(Xtr, y[tr], categorical_feature=CATEG)
        dva = lgb.Dataset(Xva, y[va], categorical_feature=CATEG)
        m = lgb.train(params, dtr, rounds, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        oof[va] = m.predict(Xva, num_iteration=m.best_iteration)
        iters.append(m.best_iteration)
    return oof, int(np.mean(iters))


prior = np.full(len(y_cls), y_cls.mean())
oof_lr = np.zeros(len(y_cls))
num = [f for f in FEATURES if f not in CATEG]
for tr, va in folds:
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    lr.fit(X.iloc[tr][num].fillna(0), y_cls[tr])
    oof_lr[va] = lr.predict_proba(X.iloc[va][num].fillna(0))[:, 1]
oof_bin_nt, _ = oof_lgb(LGB_BIN, y_cls, with_text=False)
oof_bin, best_bin = oof_lgb(LGB_BIN, y_cls)


def report(name, p):
    return dict(model=name, auc=roc_auc_score(y_cls, p), logloss=log_loss(y_cls, p),
                brier=brier_score_loss(y_cls, p))


res = pd.DataFrame([report("prior rate", prior), report("logistic regression", oof_lr),
                    report("text only (TF-IDF + logistic)", 1 / (1 + np.exp(-oof_text))),
                    report("LightGBM, no text", oof_bin_nt),
                    report("LightGBM + text score", oof_bin)]).round(4)
print(res.to_string(index=False))

# %% [markdown]
# ### Calibration
# The app turns probabilities into funding goals, so they need to be calibrated, not just ranked.

# %%
frac, mean_p = calibration_curve(y_cls, oof_bin, n_bins=10, strategy="quantile")
print(pd.DataFrame({"mean predicted": mean_p.round(3), "observed": frac.round(3)}).to_string(index=False))

# %% [markdown]
# ### Precision at the top of the wall
# The sponsor wall shows the pets with the highest predicted risk. What share of the top k% really
# waited 100+ days?

# %%
order = np.argsort(-oof_bin)
for k in [0.05, 0.10, 0.20]:
    top = order[: int(k * len(order))]
    print(f"top {int(k*100)}%: precision {y_cls[top].mean():.3f} (base rate {y_cls.mean():.3f})")

# %% [markdown]
# ## 5. Ordinal adoption speed (listing coach)
# Regression on AdoptionSpeed with thresholds tuned for quadratic weighted kappa, the metric of the
# original competition, so results are comparable with public work on this data.

# %%
LGB_REG = dict(LGB_BIN, objective="regression", metric="rmse")
oof_reg, best_reg = oof_lgb(LGB_REG, y_ord.astype(float))


def apply_thr(p, t):
    return np.digitize(p, np.sort(t))


def fit_thr(p, y):
    t = np.percentile(p, np.cumsum(np.bincount(y, minlength=5) / len(y))[:-1] * 100)
    for _ in range(3):
        for i in range(4):
            best = (cohen_kappa_score(y, apply_thr(p, t), weights="quadratic"), t[i])
            for c in np.linspace(t[i] - 0.5, t[i] + 0.5, 41):
                tt = t.copy(); tt[i] = c
                k = cohen_kappa_score(y, apply_thr(p, tt), weights="quadratic")
                if k > best[0]:
                    best = (k, c)
            t[i] = best[1]
    return np.sort(t)


# thresholds fitted inside each fold's training part, so the QWK below is not optimistic
qwk_fold = []
pred_ord = np.zeros(len(y_ord), int)
for tr, va in folds:
    t = fit_thr(oof_reg[tr], y_ord[tr])
    pred_ord[va] = apply_thr(oof_reg[va], t)
    qwk_fold.append(cohen_kappa_score(y_ord[va], pred_ord[va], weights="quadratic"))
mode = np.full(len(y_ord), np.bincount(y_ord).argmax())
print("QWK majority class:", round(cohen_kappa_score(y_ord, mode, weights="quadratic"), 4))
print("QWK LightGBM (grouped CV):", round(float(np.mean(qwk_fold)), 4), "+/-", round(float(np.std(qwk_fold)), 4))
THRESH = fit_thr(oof_reg, y_ord)

# What actually happened to listings in each predicted band (out-of-fold). The app shows this row
# instead of a made-up "months waiting" number: e.g. "of listings like this, 41% were adopted
# within a month and 22% were still waiting after 100 days".
band_oof = pred_ord
BAND_OUTCOMES = (pd.crosstab(band_oof, y_ord, normalize="index")
                 .reindex(index=range(5), columns=range(5), fill_value=0.0))
print(BAND_OUTCOMES.round(3))

# %% [markdown]
# ## 6. Error analysis

# %%
df["oof_bin"], df["err"] = oof_bin, np.abs(oof_bin - y_cls)
seg = []
for col, bins in [("Type", None), ("Age", [-1, 3, 12, 36, 1000]), ("PhotoAmt", [-1, 0, 2, 5, 100]),
                  ("Quantity", [0, 1, 3, 100]), ("rescuer_listings", [0, 1, 5, 50, 10000])]:
    key = df[col] if bins is None else pd.cut(df[col], bins)
    for v, g in df.groupby(key, observed=True):
        if len(g) >= 50 and g.long_stay.nunique() == 2:
            seg.append(dict(segment=f"{col}={v}", n=len(g), rate=g.long_stay.mean(),
                            auc=roc_auc_score(g.long_stay, g.oof_bin)))
print(pd.DataFrame(seg).round(3).to_string(index=False))

# %% [markdown]
# ## 6b. Fairness check
# The sponsor wall puts the top 20% of predicted risk in front of sponsors. A pet that really waits
# 100+ days should have the same chance of being on the wall whether it is a cat or a dog, mixed or
# pure breed, or listed in a small state. For each group: real long-stay rate, mean predicted risk
# (calibration), AUC, and the share of its real long-stayers that make the wall (recall).

# %%
wall_cut = np.quantile(oof_bin, 0.80)
df["on_wall"] = (oof_bin >= wall_cut).astype(int)
top_st = df.State.value_counts().index[:5]
fair_groups = {"Type": df.Type.map({1: "dog", 2: "cat"}),
          "breed": df.pure_breed.map({1: "pure or single breed", 0: "mixed"}),
          "State": df.State.where(df.State.isin(top_st), "other").astype(str)}
fair = []
for name, key in fair_groups.items():
    for v, g in df.groupby(key, observed=True):
        if len(g) < 100 or g.long_stay.nunique() < 2:
            continue
        ls = g[g.long_stay == 1]
        fair.append(dict(group=name, value=str(v), n=int(len(g)), rate=float(g.long_stay.mean()),
                         mean_pred=float(g.oof_bin.mean()), auc=float(roc_auc_score(g.long_stay, g.oof_bin)),
                         wall_recall=float(ls.on_wall.mean())))
FAIR = pd.DataFrame(fair)
print(FAIR.round(3).to_string(index=False))
gap = FAIR.groupby("group").wall_recall.agg(lambda s: s.max() - s.min())
print("largest wall-recall gap within a grouping:", gap.round(3).to_dict())

# %% [markdown]
# ## 6d. Language of the description
# Many PetFinder.my descriptions are in Malay or Chinese. The text score uses English-style word
# tokens, and Chinese has no spaces, so a Chinese description becomes a few long unseen tokens.
# Does the model serve listings in each language equally well?

# %%
MALAY = set("yang dan untuk ini itu tidak sangat boleh saya dia kami sudah dengan ada akan mahu "
            "kucing anjing comel bulu manja makan rumah anak sila hubungi baik juga lagi".split())


def desc_lang(t):
    t = str(t) if isinstance(t, str) else ""
    if not t.strip():
        return "none"
    if sum("\u4e00" <= ch <= "\u9fff" for ch in t) >= 5:
        return "chinese"
    w = re.findall(r"[a-z]+", t.lower())
    if w and sum(x in MALAY for x in w) / len(w) >= 0.15:
        return "malay"
    return "english"


df["desc_lang"] = desc.map(desc_lang)
LANG = []
for v, g in df.groupby("desc_lang"):
    if len(g) < 50 or g.long_stay.nunique() < 2:
        continue
    ls = g[g.long_stay == 1]
    LANG.append(dict(value=v, n=int(len(g)), rate=float(g.long_stay.mean()),
                     mean_pred=float(g.oof_bin.mean()), auc=float(roc_auc_score(g.long_stay, g.oof_bin)),
                     text_auc=float(roc_auc_score(g.long_stay, oof_text[g.index.map(df.index.get_loc)])),
                     wall_recall=float(ls.on_wall.mean())))
LANG = pd.DataFrame(LANG)
print(LANG.round(3).to_string(index=False))

# Experiment: give the model the language signal directly and see whether the calibration gap closes.
# Both features can be computed in the browser from the description text.
def lang_feats(t):
    t = str(t) if isinstance(t, str) else ""
    cjk = sum("\u4e00" <= ch <= "\u9fff" for ch in t)
    w = re.findall(r"[a-z]+", t.lower())
    return [cjk / max(len(t), 1), (sum(x in MALAY for x in w) / len(w)) if w else 0.0]


LANG_COLS = ["cjk_share", "malay_share"]
lf = pd.DataFrame([lang_feats(t) for t in desc], columns=LANG_COLS, index=df.index)
Xl = pd.concat([X, lf], axis=1)
oof_l = np.zeros(len(y_cls))
for k, (tr, va) in enumerate(folds):
    Xtr, Xva = Xl.iloc[tr].copy(), Xl.iloc[va].copy()
    Xtr["text_score"], Xva["text_score"] = TEXT_FOLD[k]
    m = lgb.train(LGB_BIN, lgb.Dataset(Xtr, y_cls[tr], categorical_feature=CATEG), 2000,
                  valid_sets=[lgb.Dataset(Xva, y_cls[va], categorical_feature=CATEG)],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    oof_l[va] = m.predict(Xva, num_iteration=m.best_iteration)
df["oof_lang"] = oof_l
LANG_EXP = dict(auc_without=float(roc_auc_score(y_cls, oof_bin)), auc_with=float(roc_auc_score(y_cls, oof_l)),
                by_lang=[dict(value=v, n=int(len(g)), rate=float(g.long_stay.mean()),
                              pred_without=float(g.oof_bin.mean()), pred_with=float(g.oof_lang.mean()))
                         for v, g in df.groupby("desc_lang") if len(g) >= 50])
print(json.dumps(LANG_EXP, indent=1))

# %% [markdown]
# ## 6c. Photo metadata experiment (research only, not shipped)
# Each listing's first photo has a Google Vision JSON in `train_metadata`. Do photo quality signals
# (label confidence, how many labels, how much of the frame one colour fills, crop confidence)
# add anything over the listing fields? The browser app cannot call Vision, so this only decides
# whether an in-browser photo model is worth building.

# %%
def photo_meta(pid):
    path = os.path.join(adopt_root, "train_metadata", f"{pid}-1.json")
    if not os.path.exists(path):
        return [np.nan] * 4
    d = json.load(open(path, encoding="utf-8"))
    labels = d.get("labelAnnotations", [])
    colors = d.get("imagePropertiesAnnotation", {}).get("dominantColors", {}).get("colors", [])
    crops = d.get("cropHintsAnnotation", {}).get("cropHints", [])
    return [max([l.get("score", 0) for l in labels], default=np.nan), len(labels),
            max([c.get("pixelFraction", 0) for c in colors], default=np.nan),
            crops[0].get("confidence", np.nan) if crops else np.nan]


PHOTO_COLS = ["ph_top_label", "ph_n_labels", "ph_dom_colour", "ph_crop_conf"]
ph = pd.DataFrame([photo_meta(p) for p in df.PetID], columns=PHOTO_COLS, index=df.index)
print("listings with photo metadata:", int(ph.ph_n_labels.notna().sum()))
PHOTO_EXP = None
if ph.ph_n_labels.notna().sum() > 500:
    Xp = pd.concat([X, ph], axis=1)
    oof_ph = np.zeros(len(y_cls))
    for k, (tr, va) in enumerate(folds):
        Xtr, Xva = Xp.iloc[tr].copy(), Xp.iloc[va].copy()
        Xtr["text_score"], Xva["text_score"] = TEXT_FOLD[k]
        m = lgb.train(LGB_BIN, lgb.Dataset(Xtr, y_cls[tr], categorical_feature=CATEG), 2000,
                      valid_sets=[lgb.Dataset(Xva, y_cls[va], categorical_feature=CATEG)],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        oof_ph[va] = m.predict(Xva, num_iteration=m.best_iteration)
    fold_lift = [roc_auc_score(y_cls[va], oof_ph[va]) - roc_auc_score(y_cls[va], oof_bin[va])
                 for _, va in folds]
    PHOTO_EXP = dict(auc_without=float(roc_auc_score(y_cls, oof_bin)),
                     auc_with=float(roc_auc_score(y_cls, oof_ph)),
                     fold_lift=[round(float(x), 4) for x in fold_lift])
    print(PHOTO_EXP)

# %% [markdown]
# Worst confident misses: pets the model called safe that waited 100+ days. These are the pets a
# sponsor wall would miss, so they shape the "manual nominate" button in the app.

# %%
miss = df[(df.long_stay == 1)].sort_values("oof_bin").head(10)
print(miss[["Type", "Age", "PhotoAmt", "Fee", "Quantity", "desc_words", "rescuer_listings", "oof_bin"]].to_string(index=False))

# %% [markdown]
# ## 7. Photo-composition flags (Pawpularity data): an honest negative result
# Before building a photo-tips feature we checked whether the 12 binary flags predict Pawpularity.

# %%
pw = pd.read_csv(paw_csv)
flags = [c for c in pw.columns if c not in ("Id", "Pawpularity")]
kf = KFold(5, shuffle=True, random_state=SEED)
oof_pw = np.zeros(len(pw))
for tr, va in kf.split(pw):
    r = Ridge(alpha=1.0).fit(pw.iloc[tr][flags], pw.Pawpularity.iloc[tr])
    oof_pw[va] = r.predict(pw.iloc[va][flags])
rmse_mean = mean_squared_error(pw.Pawpularity, np.full(len(pw), pw.Pawpularity.mean())) ** 0.5
rmse_ridge = mean_squared_error(pw.Pawpularity, oof_pw) ** 0.5
print(f"RMSE predict-the-mean {rmse_mean:.3f}  ridge on flags {rmse_ridge:.3f}")
# If ridge barely beats the mean, the flags carry little signal and the app should not sell
# flag-based photo advice. Photo count (from the adoption data) is used instead.

# %% [markdown]
# ## 8. Listing coach: what-if effects
# For each actionable change we score every listing with and without the change and report the
# average change in predicted long-stay risk. This is a model what-if, not a causal estimate;
# the app says so to users.

# %%
X = X_full[FEATURES_T]   # from here on the text score is a regular feature
final_bin = lgb.train(LGB_BIN, lgb.Dataset(X, y_cls, categorical_feature=CATEG), best_bin)
final_reg = lgb.train(LGB_REG, lgb.Dataset(X, y_ord.astype(float), categorical_feature=CATEG), best_reg)
base = final_bin.predict(X)
rows = []
for feat, values in ACTIONABLE.items():
    for v in values:
        Xc = X.copy()
        mask = (Xc[feat] < v) if feat in ("PhotoAmt", "VideoAmt", "desc_words") else (Xc[feat] != v)
        if mask.sum() == 0:
            continue
        Xc.loc[mask, feat] = v
        if feat == "desc_words":
            Xc.loc[mask, "desc_len"] = v * 5.5
        if feat == "Fee":
            Xc.loc[mask, "free"] = 1
        d = final_bin.predict(Xc[mask]) - base[mask.values]
        rows.append(dict(change=f"{feat} -> {v}", listings_affected=int(mask.sum()),
                         mean_risk_change=d.mean(), share_improved=(d < 0).mean()))
whatif = pd.DataFrame(rows).sort_values("mean_risk_change").round(4)
print(whatif.to_string(index=False))

# %% [markdown]
# ### 8b. Do the tips hold up in the raw data? A matched check
# The what-ifs above come from the model, so they can only repeat what it learned. Here we ask the
# data directly: among listings that look alike on everything else, did the ones that took the tip
# wait 100+ days less often? For each tip a logistic model gives every listing its chance of having
# taken the tip (a propensity score) from all the other listing fields. Listings are cut into ten
# strata of that score, the treated and control long-stay rates are compared inside each stratum,
# and the gaps are averaged weighted by treated count. Treated listings with no comparable controls
# are dropped (the share kept is shown). The interval is a bootstrap over rescuers, so one large
# rescuer cannot drive the result. This is still observational: it can confirm or contradict a tip,
# not prove it.

# %%
# treated, control, and the fields that define the tip (left out of the propensity model)
TIPS = {
    "photos 5+ (vs 1-2)": (df.PhotoAmt >= 5, df.PhotoAmt.between(1, 2), {"PhotoAmt"}),
    "no fee (vs a fee)": (df.Fee == 0, df.Fee > 0, {"Fee", "free"}),
    "description 60+ words (vs under 30)": (df.desc_words >= 60, df.desc_words < 30,
                                            {"desc_words", "desc_len", "sent_score", "sent_mag"}),
    "a video (vs none)": (df.VideoAmt > 0, df.VideoAmt == 0, {"VideoAmt"}),
}
NUMERIC_PS = [f for f in FEATURES if f not in CATEG]
top_states = df.State.value_counts().index[:6]
state_dummies = pd.get_dummies(df.State.where(df.State.isin(top_states), -1), prefix="st").astype(float)
breed_dummies = pd.get_dummies(df.Breed1.where(df.Breed1.isin(df.Breed1.value_counts().index[:8]), -1),
                               prefix="br").astype(float)


def matched_change(idx, t, c, drop):
    """Propensity-stratified treated-minus-control long-stay rate on rows idx (may repeat)."""
    t, c = t.values[idx], c.values[idx]
    keep = t | c
    idx, t = idx[keep], t[keep]
    cols = [f for f in NUMERIC_PS if f not in drop]
    Z = np.hstack([df[cols].values[idx].astype(float), state_dummies.values[idx], breed_dummies.values[idx]])
    Z = np.nan_to_num(Z)
    ps = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, C=1.0)).fit(Z, t).predict_proba(Z)[:, 1]
    lo, hi = ps[~t].min(), ps[~t].max()             # overlap: treated need comparable controls
    ok = (ps >= lo) & (ps <= hi)
    cuts = np.quantile(ps[ok & t], np.linspace(0, 1, 11)) if (ok & t).sum() >= 10 else None
    if cuts is None:
        return np.nan, 0.0
    strata = np.clip(np.searchsorted(cuts, ps, side="right") - 1, 0, 9)
    yv = y_cls[idx]
    num = den = 0.0
    for k in range(10):
        m = ok & (strata == k)
        nt, nc = (m & t).sum(), (m & ~t).sum()
        if nt and nc:
            num += nt * (yv[m & t].mean() - yv[m & ~t].mean())
            den += nt
    return (num / den if den else np.nan), den / max(t.sum(), 1)


rng = np.random.default_rng(SEED)
resc = df.RescuerID.values
uniq = np.unique(resc)
by_resc = {r: np.flatnonzero(resc == r) for r in uniq}
all_idx = np.arange(len(df))
match_rows = []
for name, (t, c, drop) in TIPS.items():
    est, kept = matched_change(all_idx, t, c, drop)
    boots = []
    for _ in range(100):
        idx = np.concatenate([by_resc[r] for r in rng.choice(uniq, len(uniq), replace=True)])
        b, _ = matched_change(idx, t, c, drop)
        if not np.isnan(b):
            boots.append(b)
    lo, hi = np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan)
    raw = y_cls[t.values].mean() - y_cls[c.values].mean()
    match_rows.append(dict(tip=name, treated=int(t.sum()), control=int(c.sum()), share_kept=round(kept, 3),
                           raw_change=round(raw, 4), matched_change=round(est, 4),
                           ci_low=round(lo, 4), ci_high=round(hi, 4)))
MATCHED = pd.DataFrame(match_rows)
print(MATCHED.to_string(index=False))
# Read it next to the what-if table: a tip is kept in the app only if the matched-pair change has
# the same sign as the model's what-if. A matched change near zero with a wide interval is reported
# as "not confirmed" in the writeup rather than hidden.

# %% [markdown]
# ## 9. Export for the browser
# LightGBM's JSON dump is evaluated by a ~60-line JavaScript tree walker in the app.

# %%
KEEP = {"split_index", "split_feature", "threshold", "decision_type", "default_left",
        "missing_type", "left_child", "right_child", "leaf_value"}


def slim(node):
    # keep only what the JS evaluator reads, and round floats: cuts the file several-fold
    out = {}
    for k, v in node.items():
        if k not in KEEP:
            continue
        if isinstance(v, dict):
            v = slim(v)
        elif isinstance(v, float):
            v = float(f"{v:.9g}")
        out[k] = v
    return out


def slim_model(b):
    d = b.dump_model()
    return dict(objective=d["objective"], feature_names=d["feature_names"],
                tree_info=[dict(tree_structure=slim(t["tree_structure"])) for t in d["tree_info"]])


vec, tlr = TEXT_MODEL
vocab = vec.vocabulary_
terms = sorted(vocab, key=vocab.get)
text_js = dict(terms=terms, idf=[round(float(x), 6) for x in vec.idf_],
               coef=[round(float(x), 6) for x in tlr.coef_[0]], intercept=float(tlr.intercept_[0]))
meta = dict(features=FEATURES_T, categorical=CATEG, thresholds=THRESH.tolist(),
            base_rate=float(y_cls.mean()), cv=res.to_dict("records"),
            qwk=float(np.mean(qwk_fold)), whatif=whatif.to_dict("records"), coached=COACHED,
            matched=MATCHED.to_dict("records"),
            band_outcomes=BAND_OUTCOMES.values.round(4).tolist(),
            fairness=FAIR.round(4).to_dict("records"), photo_exp=PHOTO_EXP, language=LANG.round(4).to_dict("records"), lang_exp=LANG_EXP)
json.dump(dict(meta=meta, text=text_js, long_stay=slim_model(final_bin), speed=slim_model(final_reg)),
          open(os.path.join(OUT, "furfund_model.json"), "w"), separators=(",", ":"))
# check the slim export predicts exactly like LightGBM (python walker, same logic as gbdt.js)


def walk(node, x):
    while "split_index" in node:
        v = x[node["split_feature"]]
        nan = v is None or (isinstance(v, float) and np.isnan(v))
        if node["decision_type"] == "==":
            if nan and node["missing_type"] == "NaN":
                left = False
            else:
                v = 0 if nan else v
                left = v >= 0 and int(v) in [int(c) for c in str(node["threshold"]).split("||")]
        elif node["missing_type"] == "NaN" and nan:
            left = node["default_left"]
        else:
            v = 0 if nan else v
            left = node["default_left"] if (node["missing_type"] == "Zero" and v == 0) else v <= node["threshold"]
        node = node["left_child"] if left else node["right_child"]
    return node["leaf_value"]


sm = slim_model(final_bin)
xs = X.head(200).to_numpy(dtype=float)
raw = np.array([sum(walk(t["tree_structure"], x) for t in sm["tree_info"]) for x in xs])
print("slim export max abs diff vs LightGBM:",
      float(np.max(np.abs(1 / (1 + np.exp(-raw)) - final_bin.predict(X.head(200))))))
# a reference vector so the JS port can be checked against Python
ref = X.head(20).copy()
ref["Description"] = desc.head(20).values
ref["text_score_live"] = text_score(TEXT_MODEL, np.arange(20))
ref["p_long_stay"] = final_bin.predict(X.head(20))
ref["speed_raw"] = final_reg.predict(X.head(20))
ref.to_json(os.path.join(OUT, "reference_predictions.json"), orient="records")
print("exported", os.path.getsize(os.path.join(OUT, "furfund_model.json")) // 1024, "KB")
