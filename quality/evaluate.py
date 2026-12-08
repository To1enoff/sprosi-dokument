"""Measure retrieval coverage and prepare a separate human review of Gemini answers."""

import argparse
import json
from pathlib import Path
from sys import exit

from rag.answers import answer_question, configured_provider, normalize
from rag.demo import load_demo
from rag.documents import extract_document
from rag.search import SEARCH_LIMIT, SearchIndex

QUALITY = Path(__file__).resolve().parent
MEMO = "Памятка по документообороту.txt"
VERDICTS = {"подтверждён", "частично", "не подтверждён"}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def resolve_gold(case, corpus, scope):
    keys = set()
    for ref in case["evidence"]:
        if ref["doc"] not in scope:
            raise ValueError(f"{case['id']}: эталон за пределами выбранных документов.")
        fragments = [
            item for item in corpus[ref["doc"]].fragments
            if item.page == ref.get("page")
            and (item.page is not None or [item.line_start, item.line_end] == ref["lines"])
            and normalize(ref["quote"]) in normalize(item.text)
        ]
        if len(fragments) != 1:
            raise ValueError(f"{case['id']}: эталонная цитата должна указывать на один фрагмент: {ref}")
        keys.add(fragments[0].id)
    return keys


def describe(item):
    return {"id": item.id, "file": item.filename, "location": item.location, "text": item.text}


def evaluate(provider):
    memo_path = QUALITY / MEMO
    corpus = {"policy": load_demo(), "memo": extract_document(MEMO, memo_path.read_bytes())}
    cases = json.loads((QUALITY / "questions.json").read_text(encoding="utf-8"))
    index = SearchIndex()
    for document in corpus.values():
        index.add(document)
    counts = {"answerable": 0, "complete_top5": 0, "gold_found": 0, "gold_total": 0,
              "unanswerable": 0, "unanswerable_with_hits": 0}
    live_cases = []
    for case in cases:
        scope = case.get("documents", ["policy"])
        selected = [corpus[key].id for key in scope]
        gold = resolve_gold(case, corpus, scope)
        hits = index.search(case["question"], selected)
        found = len(gold.intersection(item.id for item in hits))
        if gold:
            counts["answerable"] += 1
            counts["complete_top5"] += found == len(gold)
            counts["gold_found"] += found
            counts["gold_total"] += len(gold)
            detail = f"{found}/{len(gold)} нужных фрагментов"
        else:
            counts["unanswerable"] += 1
            counts["unanswerable_with_hits"] += bool(hits)
            detail = f"без ответа, результатов поиска: {len(hits)}"
        print(f"{case['id']} · {detail} · {case['question']}", flush=True)
        if provider:
            answer = answer_question(case["question"], hits, selected, provider=provider)
            claims = [
                {
                    "text": claim.text,
                    "quote_check": claim.verified,
                    "issues": claim.issues,
                    "citations": [
                        {"source": describe(c.fragment), "quote": c.quote} for c in claim.citations
                    ],
                }
                for claim in answer.claims
            ]
            live_cases.append({
                **case, "documents": [corpus[key].filename for key in scope],
                "retrieved": [describe(hit) for hit in hits], "status": answer.status,
                "message": answer.message, "claims": claims,
            })
    complete, total = counts["complete_top5"], counts["answerable"]
    print(f"Все нужные фрагменты в топ-{SEARCH_LIMIT}: {complete}/{total} ({complete / total:.1%})")
    print(f"Покрытие отдельных фрагментов: {counts['gold_found']}/{counts['gold_total']}")
    print(f"Вопросы без ответа с результатами поиска: {counts['unanswerable_with_hits']}/{counts['unanswerable']}")
    return live_cases


def review(report_path, review_path):
    report = json.loads(report_path.read_text(encoding="utf-8"))
    scores = json.loads(review_path.read_text(encoding="utf-8"))
    if set(scores) != {case["id"] for case in report["cases"]}:
        raise ValueError("В рецензии должны быть все вопросы из отчёта.")
    supported = checked = correct = assessed = errors = 0
    for case in report["cases"]:
        key = case["id"]
        row = scores[key]
        verdicts = row["claims"]
        if case["status"] == "api_error":
            errors += 1
            if row["correct"] is not None or verdicts:
                raise ValueError(f"{key}: для ошибки API требуется correct=null и пустой claims.")
            continue
        if (
            type(row["correct"]) is not bool or len(verdicts) != len(case["claims"])
            or any(verdict not in VERDICTS for verdict in verdicts)
        ):
            raise ValueError(f"{key}: заполните вердикт для каждого вывода и итоговую оценку.")
        checked += len(verdicts)
        supported += verdicts.count("подтверждён")
        assessed += 1
        correct += row["correct"]
    print(f"Модель: {report['model']}")
    print(f"Выводы, смысл которых полностью подтверждён цитатами: {supported}/{checked}")
    print(f"Полностью корректные ответы: {correct}/{assessed}")
    print(f"Ошибки API: {errors}/{len(report['cases'])}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="отправить вопросы и фрагменты демо в Gemini")
    parser.add_argument("--report", type=Path, default=Path("live-report.json"))
    parser.add_argument("--reviews", type=Path, help="свести заполненную ручную оценку из этого файла")
    args = parser.parse_args()
    if args.reviews:
        review(args.report, args.reviews)
        return 0
    provider = configured_provider() if args.live else None
    if args.live and provider is None:
        print("Живая модель: GEMINI_API_KEY отсутствует. Вызовы API не выполнялись.")
        return 2
    live_cases = evaluate(provider)
    if provider:
        write_json(args.report, {"model": provider.model, "cases": live_cases})
        template = {
            case["id"]: {"correct": None, "claims": [None for _ in case["claims"]], "notes": ""}
            for case in live_cases
        }
        template_path = args.report.with_name(f"{args.report.stem}-reviews.json")
        write_json(template_path, template)
        errors = sum(case["status"] == "api_error" for case in live_cases)
        print(f"Ответы модели: {args.report}. Шаблон ручной оценки: {template_path}. Ошибки API: {errors}.")
    return 0


if __name__ == "__main__":
    exit(main())
