from pathlib import Path
from ucimlrepo import fetch_ucirepo

d = fetch_ucirepo(id=336)
df = d.data.features.copy()
df["classification"] = d.data.targets.iloc[:, 0].astype(str).str.strip()

out = Path(__file__).parent / "data" / "kidney_disease.csv"
out.parent.mkdir(exist_ok=True)
df.to_csv(out, index=False)
print("Saved to", out)
print(df.shape)
print(df["classification"].value_counts())