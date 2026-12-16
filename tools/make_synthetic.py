"""Make a small synthetic dataset in the PetFinder Adoption Prediction layout.
Only for smoke-testing the notebook outside Kaggle. Not real data."""
import json, os, sys
import numpy as np, pandas as pd

out = sys.argv[1]
rng = np.random.default_rng(0)
n = 3000
os.makedirs(f"{out}/petfinder-adoption-prediction/train", exist_ok=True)
os.makedirs(f"{out}/petfinder-adoption-prediction/train_sentiment", exist_ok=True)
os.makedirs(f"{out}/petfinder-pawpularity-score", exist_ok=True)
df = pd.DataFrame({
    "Type": rng.integers(1, 3, n), "Name": np.where(rng.random(n) < .9, "Buddy", ""),
    "Age": rng.choice([1, 2, 3, 4, 6, 12, 24, 36, 60], n), "Breed1": rng.choice([307, 266, 265, 299, 179], n),
    "Breed2": rng.choice([0, 0, 0, 307], n), "Gender": rng.integers(1, 4, n),
    "Color1": rng.integers(1, 8, n), "Color2": rng.integers(0, 8, n), "Color3": rng.integers(0, 8, n),
    "MaturitySize": rng.integers(1, 4, n), "FurLength": rng.integers(1, 4, n),
    "Vaccinated": rng.integers(1, 4, n), "Dewormed": rng.integers(1, 4, n), "Sterilized": rng.integers(1, 4, n),
    "Health": rng.choice([1, 1, 1, 2, 3], n), "Quantity": rng.choice([1, 1, 1, 2, 3, 5], n),
    "Fee": rng.choice([0, 0, 0, 50, 100, 300], n), "State": rng.choice([41326, 41401, 41327], n),
    "RescuerID": [f"r{i}" for i in rng.integers(0, 400, n)], "VideoAmt": rng.choice([0, 0, 0, 1], n),
    "Description": ["friendly cat looking for a home " * int(k) for k in rng.integers(1, 20, n)],
    "PetID": [f"p{i:05d}" for i in range(n)], "PhotoAmt": rng.integers(0, 12, n).astype(float),
})
logit = -0.6 + 0.02 * df.Age - 0.12 * df.PhotoAmt + 0.3 * (df.Type == 1) + 0.002 * df.Fee + rng.normal(0, 1, n)
df["AdoptionSpeed"] = pd.cut(logit, [-np.inf, -2.2, -1.2, -0.4, 0.4, np.inf], labels=False).astype(int)
df.to_csv(f"{out}/petfinder-adoption-prediction/train/train.csv", index=False)
for pid in df.PetID[:2000]:
    json.dump({"documentSentiment": {"magnitude": float(rng.random() * 3), "score": float(rng.normal(.3, .3))}},
              open(f"{out}/petfinder-adoption-prediction/train_sentiment/{pid}.json", "w"))
pd.DataFrame({"Id": range(9)}).to_csv(f"{out}/petfinder-adoption-prediction/breed_labels.csv", index=False)
flags = ["Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory", "Group", "Collage", "Human", "Occlusion", "Info", "Blur"]
m = 2000
pw = pd.DataFrame(rng.integers(0, 2, (m, 12)), columns=flags)
pw.insert(0, "Id", [f"i{i}" for i in range(m)])
pw["Pawpularity"] = np.clip(rng.normal(38, 20, m), 1, 100).round().astype(int)
pw.to_csv(f"{out}/petfinder-pawpularity-score/train.csv", index=False)
print("wrote", out)
