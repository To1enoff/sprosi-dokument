"""Load the bundled PDF and materialize its two saved responses."""

import json
from pathlib import Path

from .answers import normalize
from .documents import extract_document

FOLDER = Path(__file__).resolve().parents[1] / "demo"
DEMO_FILE = "Положение о командировках.pdf"
HOTEL_QUESTION = "Сколько можно потратить на гостиницу в Алматы?"
BREAKFAST_QUESTION = "Оплатят ли завтрак?"
QUESTIONS = (HOTEL_QUESTION, BREAKFAST_QUESTION)


def load_demo():
    return extract_document(DEMO_FILE, (FOLDER / DEMO_FILE).read_bytes())


def question_key(question):
    return normalize(question).casefold().rstrip("?.! ").strip()


def saved_response(question, selected_ids, demo):
    if set(selected_ids) != {demo.id}:
        return None
    path = FOLDER / "saved_answers.json"
    answers = json.loads(path.read_text(encoding="utf-8"))
    saved = next((entry for entry in answers if question_key(entry["question"]) == question_key(question)), None)
    if saved is None:
        return None
    claims = []
    for claim in saved["claims"]:
        citations = []
        for source in claim["citations"]:
            matching = [
                fragment.id for fragment in demo.fragments
                if fragment.page == source["page"] and normalize(source["quote"]) in normalize(fragment.text)
            ]
            key = matching[0] if len(matching) == 1 else ""
            citations.append({"fragment_id": key, "quote": source["quote"]})
        claims.append({"text": claim["text"], "citations": citations})
    return {"status": saved["status"], "claims": claims}
