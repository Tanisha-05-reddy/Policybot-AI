from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import json

app = FastAPI()

# ---------- CORS (VERY IMPORTANT) ----------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------- LOAD DATA ----------
with open("FINAL_READY.json", "r") as f:
    schemes = json.load(f)

# ---------- REQUEST MODEL ----------
class Query(BaseModel):
    message: str
    top_k: int = 3


# ---------- SMART SEARCH ----------
def search_schemes(query):
    query = query.lower()
    results = []

    for scheme in schemes:
        name = scheme.get("Scheme Name", "")
        benefits = scheme.get("Benefits", "")
        eligibility = scheme.get("Eligibility", "")

        full_text = (name + " " + benefits + " " + eligibility).lower()

        # scoring
        score = sum(word in full_text for word in query.split())

        if score > 0:
            results.append((score, scheme))

    # sort by best match
    results.sort(reverse=True, key=lambda x: x[0])

    return [r[1] for r in results[:3]]


# ---------- CLEAN NAME ----------
def clean_name(name):
    if (
        len(name) > 120 or
        name.lower().startswith("the ") or
        "Government of India" in name
    ):
        return "Relevant Government Scheme"
    return name


# ---------- CHAT API ----------
@app.post("/chat")
def chat(q: Query):

    results = search_schemes(q.message)

    if not results:
        return {
            "intent": "no_match",
            "confidence": 0.3,
            "response": "❌ No matching scheme found",
            "schemes": []
        }

    response_text = ""

    for s in results:
        name = clean_name(s["Scheme Name"])

        response_text += f"\n\n### {name}\n"
        response_text += f"**Benefits:** {s['Benefits'][:200]}\n\n"
        response_text += f"**Eligibility:** {s['Eligibility'][:200]}\n"

    return {
        "intent": "scheme_search",
        "confidence": 0.9,
        "response": response_text,
        "schemes": [
            {
                "title": clean_name(s["Scheme Name"]),
                "description": s["Benefits"][:150],
                "url": s["Link"]
            }
            for s in results
        ]
    }


# ---------- STATUS ----------
@app.get("/status")
def status():
    return {"status": "ready"}