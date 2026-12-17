"""Listings coached, and money raised, per extra pet that leaves within 100 days.

Uses the matched-check effects stored in app/furfund_model.json (meta.matched).
follow_rate is an assumption: the share of coached listings that act on a tip.
"""
import argparse, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--model", default=os.path.join(HERE, "..", "app", "furfund_model.json"))
ap.add_argument("--follow_rate", type=float, default=0.5)
ap.add_argument("--unlock_avg", type=float, default=5.0)
ap.add_argument("--out", default=os.path.join(HERE, "cost_per_adoption_results.json"))
a = ap.parse_args()

matched = json.load(open(a.model))["meta"]["matched"]
rows = []
for r in matched:
    confirmed = r["ci_high"] < 0
    def per(eff):
        return None if eff >= 0 else 1 / (a.follow_rate * -eff)
    n_mid, n_best, n_worst = per(r["matched_change"]), per(r["ci_low"]), per(r["ci_high"])
    rows.append({
        "tip": r["tip"], "confirmed": confirmed,
        "listings_per_extra_pet": round(n_mid, 1) if n_mid else None,
        "range": [round(n_best, 1) if n_best else None, round(n_worst, 1) if n_worst else None],
        "rm_raised_per_extra_pet": round(n_mid * a.unlock_avg) if n_mid else None,
    })
    if confirmed:
        print(f"{r['tip']}: about {n_mid:.0f} coached listings per extra pet out within 100 days "
              f"(range {n_best:.0f} to {n_worst:.0f}), RM{n_mid * a.unlock_avg:.0f} raised along the way")
    else:
        print(f"{r['tip']}: not confirmed, interval crosses zero")
json.dump({"follow_rate": a.follow_rate, "unlock_avg": a.unlock_avg, "rows": rows},
          open(a.out, "w"), indent=1)
