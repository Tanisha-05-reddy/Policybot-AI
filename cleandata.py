import json
import pandas as pd

with open("FINAL_DATA.json", "r") as f:
    data = json.load(f)

cleaned = []

def clean_section(text, keyword):
    parts = text.split(keyword)

    if len(parts) < 2:
        return ""

    content = parts[-1]

    stops = ["Eligibility", "Exclusions", "Application Process",
             "Documents Required", "Frequently Asked Questions"]

    for stop in stops:
        if stop in content and stop != keyword:
            content = content.split(stop)[0]

    return content.strip()[:800]


for item in data:
    text = item.get("Full Details", "")

    if "Details" in text:
        text = text.split("Details", 1)[-1]

    lines = [l.strip() for l in text.split("\n") if l.strip()]

    # name extraction
    name = ""
    for i in range(len(lines)):
        if "Ministry" in lines[i] and i+1 < len(lines):
            name = lines[i+1]
            break

    if name == "":
        for line in lines:
            if "Scholarship" in line or "Scheme" in line:
                name = line
                break

    benefits = clean_section(text, "Benefits")
    eligibility = clean_section(text, "Eligibility")
    documents = clean_section(text, "Documents Required")
    application = clean_section(text, "Application Process")

    cleaned.append({
        "Scheme Name": name,
        "Benefits": benefits,
        "Eligibility": eligibility,
        "Documents": documents,
        "Application": application,
        "Link": item.get("Link", "")
    })

df = pd.DataFrame(cleaned)
df = df.drop_duplicates(subset=["Scheme Name"])

df.to_csv("FINAL_PERFECT.csv", index=False)

with open("FINAL_PERFECT.json", "w") as f:
    json.dump(df.to_dict(orient="records"), f, indent=4)

print("✅ CLEANING DONE")