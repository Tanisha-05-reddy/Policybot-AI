import json
import pandas as pd

with open("FINAL_PERFECT.json", "r") as f:
    data = json.load(f)

final = []

for item in data:
    name = item.get("Scheme Name", "").strip()
    benefits = item.get("Benefits", "").strip()
    eligibility = item.get("Eligibility", "").strip()

    if (
        name == "" or
        "Government of India" in name or
        len(name) < 5
    ):
        continue

    if len(benefits) < 30 or len(eligibility) < 30:
        continue

    final.append(item)

df = pd.DataFrame(final)

df.to_csv("FINAL_READY.csv", index=False)

with open("FINAL_READY.json", "w") as f:
    json.dump(final, f, indent=4)

print("✅ FINAL DATASET READY")