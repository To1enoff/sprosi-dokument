import io
import json
from unittest import TestCase
from unittest.mock import patch
from urllib.error import HTTPError

import pymupdf

from rag.answers import Gemini, answer_question, normalize
from rag.demo import BREAKFAST_QUESTION, HOTEL_QUESTION, load_demo, saved_response
from rag.documents import DocumentError, extract_document, single_page_pdf
from rag.search import SearchIndex


def answer_with(fragment_id, quote, **claimed_metadata):
    return {
        "status": "answered",
        "claims": [{
            "text": "Вывод модели",
            "citations": [{"fragment_id": fragment_id, "quote": quote, **claimed_metadata}],
        }],
    }


class GroundingTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.demo = load_demo()

    def setUp(self):
        self.index = SearchIndex()
        self.addCleanup(self.index.db.close)
        self.index.add(self.demo)
        self.selected = [self.demo.id]
        self.hits = self.index.search(HOTEL_QUESTION, self.selected)
        self.hotel = next(hit for hit in self.hits if hit.page == 3 and "30 000" in hit.text)

    def offline(self, question):
        hits = self.index.search(question, self.selected)
        return answer_question(question, hits, self.selected, saved=saved_response(question, self.selected, self.demo))

    def test_saved_hotel_answer_has_both_pages_and_preserves_condition(self):
        answer = self.offline(HOTEL_QUESTION)
        self.assertEqual(answer.status, "answered")
        self.assertEqual([claim.citations[0].fragment.page for claim in answer.claims], [2, 3])
        self.assertTrue(all(claim.verified for claim in answer.claims))
        self.assertIn("20 000 ₸ за ночь", answer.claims[0].text)
        self.assertIn("30 000 ₸ за ночь при предварительном письменном согласовании", answer.claims[1].text)
        quote = answer.claims[1].citations[0]
        self.assertIn("Без предварительного согласования", quote.after)
        self.assertIn("Повышенный лимит для Алматы", quote.before)
        with pymupdf.open(stream=single_page_pdf(self.demo.content, quote.fragment.page)) as excerpt:
            self.assertEqual(len(excerpt), 1)
            self.assertIn("30 000", excerpt[0].get_text())

    def test_saved_breakfast_answer_abstains(self):
        answer = self.offline(BREAKFAST_QUESTION)
        self.assertEqual(answer.status, "insufficient")
        self.assertIn("В выбранном документе я не нашёл сведений", answer.message)
        self.assertFalse(answer.claims)

    def test_filename_and_page_come_from_index_and_whitespace_is_normalized(self):
        payload = answer_with(self.hotel.id, "30  000\n\t₸ за ночь", page=999, filename="другой.pdf")
        answer = answer_question(HOTEL_QUESTION, self.hits, self.selected, saved=payload)
        claim = answer.claims[0]
        self.assertTrue(claim.verified)
        citation = claim.citations[0]
        self.assertEqual(citation.fragment.filename, self.demo.filename)
        self.assertEqual(citation.fragment.page, 3)
        self.assertEqual(citation.quote, "30 000 ₸ за ночь")

    def test_fabricated_quote_marks_claim_unverified(self):
        payload = answer_with(self.hotel.id, "50 000 ₸ за ночь")
        claim = answer_question(HOTEL_QUESTION, self.hits, self.selected, saved=payload).claims[0]
        self.assertFalse(claim.verified)
        self.assertIn("Цитата не найдена", claim.issues[0])
        self.assertFalse(claim.citations)

    def test_citation_outside_current_results_is_rejected(self):
        excluded = next(fragment for fragment in self.demo.fragments if fragment not in self.hits)
        payload = answer_with(excluded.id, excluded.text)
        claim = answer_question(HOTEL_QUESTION, self.hits, self.selected, saved=payload).claims[0]
        self.assertFalse(claim.verified)
        self.assertIn("отсутствует в текущей выдаче", claim.issues[0])

    def test_citation_outside_selected_documents_is_rejected(self):
        other = extract_document("другой.txt", "В Алматы гостиница стоит 50 000 ₸ за ночь.".encode())
        self.index.add(other)
        scoped = self.index.search(HOTEL_QUESTION, self.selected)
        excluded = other.fragments[0]
        self.assertNotIn(excluded, scoped)
        self.assertIn(excluded, self.index.search(HOTEL_QUESTION, [other.id]))
        payload = answer_with(excluded.id, excluded.text)
        claim = answer_question(HOTEL_QUESTION, (*scoped, excluded), self.selected, saved=payload).claims[0]
        self.assertFalse(claim.verified)
        self.assertIn("отсутствует в текущей выдаче", claim.issues[0])

    def test_http_error_is_not_abstention(self):
        provider = Gemini("test-key", "test-model")
        error = HTTPError("https://example.invalid", 429, "rate limited", {}, None)
        with patch("rag.answers.urlopen", side_effect=error):
            answer = answer_question(HOTEL_QUESTION, self.hits, self.selected, provider=provider)
        self.assertEqual(answer.status, "api_error")
        self.assertIn("HTTP 429", answer.message)
        self.assertNotIn("не нашёл сведений", answer.message)

    def test_provider_sends_only_current_fragments_and_parses_json(self):
        payload = answer_with(self.hotel.id, "30 000 ₸ за ночь")
        body = {"candidates": [{"finishReason": "STOP", "content": {"parts": [
            {"thought": True, "text": "internal"}, {"text": json.dumps(payload)},
        ]}}]}
        with patch("rag.answers.urlopen", return_value=io.BytesIO(json.dumps(body).encode())) as fetch:
            answer = answer_question(HOTEL_QUESTION, self.hits, self.selected, provider=Gemini("key", "model"))
        request = fetch.call_args.args[0]
        sent = json.loads(request.data)
        data = json.loads(sent["contents"][0]["parts"][0]["text"])
        self.assertEqual(data["question"], HOTEL_QUESTION)
        self.assertEqual([fragment["fragment_id"] for fragment in data["fragments"]], [hit.id for hit in self.hits])
        self.assertIn("данные источников", sent["systemInstruction"]["parts"][0]["text"])
        self.assertTrue(answer.claims[0].verified)

    def test_offline_never_answers_for_other_document_or_question(self):
        self.assertIsNone(saved_response(HOTEL_QUESTION, ["not-demo"], self.demo))
        self.assertEqual(self.offline("Оплатят ли такси?").status, "demo_unavailable")


class IngestionTests(TestCase):
    def test_txt_unicode_and_original_line_range(self):
        document = extract_document("правила.TXT", "Общие правила\r\n\r\nНочная оплата\r\n30 000 ₸".encode("utf-8-sig"))
        self.assertEqual(document.fragments[1].location, "строки 3–4")
        self.assertEqual(normalize(document.fragments[1].text), "Ночная оплата 30 000 ₸")

    def test_duplicate_import_does_not_duplicate_results(self):
        document = extract_document("правила.txt", "Гостиница оплачивается.".encode())
        index = SearchIndex()
        self.addCleanup(index.db.close)
        self.assertTrue(index.add(document))
        self.assertFalse(index.add(document))
        self.assertEqual(len(index.search("гостиница", [document.id])), 1)

    def test_image_only_pdf_requires_ocr(self):
        with pymupdf.open() as pdf:
            page = pdf.new_page()
            pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 20, 20), False)
            pixmap.clear_with(180)
            page.insert_image(pymupdf.Rect(10, 10, 100, 100), pixmap=pixmap)
            content = pdf.tobytes()
        with self.assertRaisesRegex(DocumentError, "OCR"):
            extract_document("скан.pdf", content)

    def test_mixed_pdf_keeps_original_page_number(self):
        with pymupdf.open() as pdf:
            pdf.new_page()
            pdf.new_page().insert_text((30, 40), "Document with selectable text")
            result = extract_document("mixed.pdf", pdf.tobytes())
        self.assertEqual(result.pages_without_text, (1,))
        self.assertEqual(result.fragments[0].page, 2)

    def test_invalid_txt_reports_encoding_error(self):
        with self.assertRaisesRegex(DocumentError, "UTF-8"):
            extract_document("плохой.txt", b"\xff\xfe")

    def test_context_shows_adjacent_txt_paragraphs_for_a_full_fragment_quote(self):
        text = "Срок действия указан выше.\n\nЛимит указан здесь.\n\nИсключение описано далее."
        document = extract_document("правила.txt", text.encode())
        hit = document.fragments[1]
        payload = answer_with(hit.id, "Лимит указан здесь.")
        answer = answer_question("Где указан лимит?", (hit,), [document.id], saved=payload)
        citation = answer.claims[0].citations[0]
        self.assertEqual(citation.fragment.location, "строка 3")
        self.assertEqual(citation.before, "Срок действия указан выше. ")
        self.assertEqual(citation.after, " Исключение описано далее.")
