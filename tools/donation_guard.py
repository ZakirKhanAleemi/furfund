"""Donation abuse filter for FurFund, trained and tested on SYNTHETIC logs only.

No competition data is used here and no real payments exist. The point is to show that the
sponsor wall can flag scripted or card-testing traffic cheaply, before a payment is created.

Synthetic traffic:
  - people: a few sponsorships, normal amounts, human form times, spread over the day
  - card testers: many tiny amounts from one browser in a burst, fast form fills
  - bots: very fast fills, honeypot sometimes filled, round amounts, many pets per session
  - mimics: scripts with human-like timing and amounts, but more sponsorships per session
The filter is two layers: hard rules (honeypot, min form time, rate limit) and an
IsolationForest on per-session features for what the rules miss.
"""
import json, sys
import numpy as np, pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score

rng = np.random.default_rng(7)


def sessions(kind, n):
    rows = []
    for _ in range(n):
        if kind == "human":
            k = rng.choice([1, 2, 3, 4, 6], p=[.6, .2, .12, .05, .03])
            amt = rng.choice([10, 20, 40, 40, 50, 100], k) * rng.uniform(.9, 1.1, k)
            form = rng.lognormal(np.log(45), .5, k)
            gaps = rng.exponential(600, k)
            honey = 0
        elif kind == "card_test":
            k = rng.integers(8, 40)
            amt = rng.uniform(1, 2, k)
            form = rng.lognormal(np.log(4), .4, k)
            gaps = rng.exponential(5, k)
            honey = 0
        elif kind == "mimic":  # a careful script that imitates people, the hard case
            k = rng.integers(4, 10)
            amt = rng.choice([10, 20, 40, 50], k) * rng.uniform(.95, 1.05, k)
            form = rng.lognormal(np.log(20), .3, k)
            gaps = rng.exponential(40, k)
            honey = 0
        else:  # bot
            k = rng.integers(3, 15)
            amt = rng.choice([1, 5, 10, 100], k).astype(float)
            form = rng.lognormal(np.log(1.5), .5, k)
            gaps = rng.exponential(2, k)
            honey = int(rng.random() < .5)
        rows.append(dict(kind=kind, n_tx=k, mean_amt=amt.mean(), min_amt=amt.min(),
                         share_under_2=(amt < 2).mean(), median_form_s=np.median(form),
                         min_form_s=form.min(), median_gap_s=np.median(gaps),
                         distinct_pets=min(k, rng.integers(1, k + 1)), honeypot=honey))
    return rows


df = pd.DataFrame(sessions("human", 3000) + sessions("card_test", 60) + sessions("bot", 60) + sessions("mimic", 60))
df["is_abuse"] = (df.kind != "human").astype(int)

# layer 1: the rules the app already enforces in the browser and server
rule = (df.honeypot == 1) | (df.min_form_s < 3) | (df.n_tx > 10)
# layer 2: IsolationForest on what is left, fitted on all traffic without labels
feats = ["n_tx", "mean_amt", "min_amt", "share_under_2", "median_form_s", "min_form_s",
         "median_gap_s", "distinct_pets"]
Z = np.log1p(df[feats])
iso = IsolationForest(n_estimators=200, contamination=0.03, random_state=0).fit(Z)
anomaly = iso.predict(Z) == -1
flag = rule | anomaly
# layer 3: velocity hold. More than 3 sponsorships within ~15 minutes goes to a review queue
# (payment held, not refused), since a person rarely funds that many pets that fast.
burst = (df.n_tx > 3) & (df.median_gap_s * (df.n_tx - 1) < 900)
held = flag | burst

res = {}
for name, f in [("rules only", rule), ("IsolationForest only", anomaly), ("rules + IsolationForest", flag),
                ("rules + IsolationForest + velocity hold", held)]:
    res[name] = dict(precision=round(precision_score(df.is_abuse, f), 3),
                     recall=round(recall_score(df.is_abuse, f), 3),
                     humans_blocked=round(float(f[df.is_abuse == 0].mean()), 4))
print(pd.DataFrame(res).T.to_string())
print("missed by kind, rules + IsolationForest:", df[(~flag) & (df.is_abuse == 1)].kind.value_counts().to_dict())
print("missed by kind, with velocity hold:", df[(~held) & (df.is_abuse == 1)].kind.value_counts().to_dict())
# Caveat: the generator and the rules were written by the same hand, so these numbers are a
# sanity check that the pipeline works, not evidence about real traffic.
if len(sys.argv) > 1:
    json.dump(res, open(sys.argv[1], "w"), indent=1)
