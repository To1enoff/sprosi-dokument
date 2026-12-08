import os
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from rag.demo import BREAKFAST_QUESTION, HOTEL_QUESTION

APP = Path(__file__).resolve().parents[1] / "app.py"


class StreamlitTests(TestCase):
    def setUp(self):
        offline = patch.dict(os.environ, {"GEMINI_API_KEY": ""})
        offline.start()
        self.addCleanup(offline.stop)
        self.app = AppTest.from_file(str(APP), default_timeout=15).run()
        self.assertFalse(self.app.exception)

    def demo_question(self, question):
        next(button for button in self.app.button if button.label == question).click().run()
        self.assertFalse(self.app.exception)

    def test_both_demo_questions_and_citation_expanders(self):
        self.assertIn("Демо без API-ключа", self.app.info[0].value)
        self.demo_question(HOTEL_QUESTION)
        self.assertTrue(any("20 000 ₸" in item.value for item in self.app.text))
        self.assertTrue(any("30 000 ₸" in item.value and "согласовании" in item.value for item in self.app.text))
        self.assertEqual(
            [item.label.rsplit(" · ", 1)[1] for item in self.app.expander if item.label.startswith("[")],
            ["стр. 2", "стр. 3"],
        )
        html = "\n".join(item.proto.body for item in self.app.get("html"))
        self.assertIn('href="#source-1">[1] стр. 2', html)
        self.assertIn('href="#source-2">[2] стр. 3', html)
        self.assertIn('id="source-2"', html)
        self.assertIn("<mark>В Алматы лимит расходов", html)
        self.assertIn("Без предварительного согласования действует общий лимит.", html)
        self.demo_question(BREAKFAST_QUESTION)
        self.assertTrue(any("В выбранном документе я не нашёл сведений" in item.value for item in self.app.info))
        self.assertFalse(any(item.label.startswith("[") for item in self.app.expander))

    def test_upload_and_search_in_single_selected_txt(self):
        self.app.file_uploader[0].set_value([
            ("заметка.txt", "Особое правило\nГостиница стоит 12 345 ₸.".encode(), "text/plain"),
            ("кодировка.txt", b"\xff", "text/plain"),
        ]).run()
        self.assertFalse(self.app.exception)
        self.assertTrue(any("заметка.txt" in item.value for item in self.app.success))
        self.assertTrue(any("кодировка.txt" in item.value and "UTF-8" in item.value for item in self.app.error))
        demo_id = self.app.multiselect[0].value[0]
        self.app.multiselect[0].unselect(demo_id).run()
        self.app.text_input[0].set_value("Сколько стоит гостиница?")
        next(button for button in self.app.button if button.label == "Спросить").click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual([item.label for item in self.app.expander], ["1. заметка.txt · строки 1–2"])
