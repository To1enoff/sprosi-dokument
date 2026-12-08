"""Streamlit entry point for Спроси документ."""

from hashlib import sha256
from html import escape
from pathlib import Path

import streamlit as st

from rag.answers import answer_question, configured_provider
from rag.demo import QUESTIONS, load_demo, saved_response
from rag.documents import DocumentError, extract_document, single_page_pdf
from rag.search import SearchIndex

st.set_page_config(page_title="Спроси документ", page_icon="📑", layout="centered")
st.html("""
<style>
.stApp .block-container {max-width: 53rem; padding-top: 3.1rem;}
[data-testid="stSidebar"] {border-right: 1px solid #dfe9e1;}
.source-context {line-height: 1.65; overflow-wrap: anywhere;}
.source-context mark {background: #d9efe0; color: #153b30; border-radius: 3px; padding: 0 .12em;}
.fragment-text {white-space: pre-wrap; line-height: 1.6; overflow-wrap: anywhere;}
</style>
""")


@st.cache_data(show_spinner=False)
def demo_document():
    return load_demo()


def add_example(question):
    st.session_state.question = question
    st.session_state.run_example = True


def show_result(question, result, hits, index):
    st.divider()
    st.header("Ответ")
    st.caption(question)
    sources = {}
    if result.status == "api_error":
        st.error(result.message)
    elif result.status in ("insufficient", "demo_unavailable"):
        st.info(result.message)
    else:
        for claim in result.claims:
            if not claim.verified:
                st.warning("Неподтверждённый вывод")
            st.text(claim.text)
            if claim.issues:
                st.caption(" ".join(dict.fromkeys(claim.issues)))
            links = []
            for citation in claim.citations:
                fragment = citation.fragment
                key = (fragment.id, citation.quote)
                number = sources.setdefault(key, (len(sources) + 1, citation))[0]
                links.append(
                    f'<a href="#source-{number}">[{number}] {escape(fragment.location)}</a>'
                )
            if links:
                st.html(" &nbsp; ".join(dict.fromkeys(links)))

    if sources:
        st.subheader("Источники")
        for number, citation in sources.values():
            fragment = citation.fragment
            st.html(f'<div id="source-{number}"></div>')
            with st.expander(f"[{number}] {fragment.filename} · {fragment.location}"):
                st.html(
                    f'<div class="source-context">{escape(citation.before)}'
                    f'<mark>{escape(citation.quote)}</mark>{escape(citation.after)}</div>'
                )
                if fragment.page is not None:
                    page = single_page_pdf(index.content(fragment.document_id), fragment.page)
                    original_name = Path(fragment.filename).stem
                    st.download_button(
                        f"Скачать страницу {fragment.page}", page,
                        file_name=f"{original_name} - стр. {fragment.page}.pdf",
                        mime="application/pdf", key=f"download_{number}", on_click="ignore",
                    )

    st.subheader(f"Найденные фрагменты ({len(hits)})")
    if not hits:
        st.caption("Поиск не вернул фрагментов по этому вопросу.")
    for number, fragment in enumerate(hits, 1):
        with st.expander(f"{number}. {fragment.filename} · {fragment.location}"):
            st.html(f'<div class="fragment-text">{escape(fragment.text)}</div>')


demo = demo_document()
provider = configured_provider()
if "index" not in st.session_state:
    index = SearchIndex()
    index.add(demo)
    st.session_state.index = index
    st.session_state.documents = {demo.id: demo.filename}
    st.session_state.imports = {}
    st.session_state.selected = [demo.id]

index = st.session_state.index
documents = st.session_state.documents

with st.sidebar:
    st.header("Документы")
    uploads = st.file_uploader(
        "Загрузить PDF или TXT", type=["pdf", "txt"], accept_multiple_files=True,
        help="PDF с текстовым слоем или TXT в UTF-8. До 20 МБ на файл.",
    )
    for upload in uploads:
        content = upload.getvalue()
        key = (upload.name, sha256(content).hexdigest())
        if key not in st.session_state.imports:
            try:
                document = extract_document(upload.name, content)
                added = index.add(document)
                if added:
                    documents[document.id] = document.filename
                    st.session_state.selected = [*st.session_state.selected, document.id]
                message = f"{upload.name} · Фрагментов: {len(document.fragments)}"
                if not added:
                    message = f"{upload.name} · Уже в списке документов."
                if document.pages_without_text:
                    pages = ", ".join(map(str, document.pages_without_text))
                    message += f" Страницы без текста пропущены: {pages}. Для сканов нужен OCR."
                st.session_state.imports[key] = ("warning" if document.pages_without_text else "success", message)
            except DocumentError as error:
                st.session_state.imports[key] = ("error", f"{upload.name} · {error}")
        level, message = st.session_state.imports[key]
        getattr(st, level)(message)

    selected = st.multiselect(
        "Искать в документах", options=list(documents), key="selected",
        format_func=lambda key: (
            f"{documents[key]} ({key[:8]})" if list(documents.values()).count(documents[key]) > 1
            else documents[key]
        ),
    )
    st.download_button(
        "Скачать демодокумент", demo.content, file_name=demo.filename,
        mime=demo.media_type, on_click="ignore",
    )

st.title("Спроси документ")
st.write("Задайте вопрос по PDF или TXT и проверьте ответ по дословным цитатам.")
if provider:
    st.caption(f"Gemini · {provider.model} · В API отправляются вопрос и найденные фрагменты.")
else:
    st.info("Демо без API-ключа · Два сохранённых ответа по положению о командировках. Поиск работает и в загруженных файлах.")

demo_selected = set(selected) == {demo.id}
if demo_selected:
    st.caption("Попробуйте на демодокументе")
    columns = st.columns([3, 2])
    for column, question in zip(columns, QUESTIONS):
        column.button(question, on_click=add_example, args=(question,), width="stretch")

with st.form("ask"):
    question = st.text_input(
        "Ваш вопрос", placeholder="Например, какие расходы возмещаются?", key="question",
        max_chars=1500,
    )
    submitted = st.form_submit_button("Спросить", type="primary", disabled=not selected)

if not selected:
    st.caption("Выберите хотя бы один документ для поиска.")

if (submitted or st.session_state.pop("run_example", False)) and selected:
    question = question.strip()
    if question:
        with st.spinner("Ищем фрагменты и проверяем цитаты…"):
            hits = index.search(question, selected)
            saved = None if provider else saved_response(question, selected, demo)
            result = answer_question(question, hits, selected, provider=provider, saved=saved)
        st.session_state.result = (tuple(selected), question, result, hits)
    else:
        st.warning("Введите вопрос.")

if "result" in st.session_state:
    previous_selection, asked, result, hits = st.session_state.result
    if set(previous_selection) == set(selected):
        show_result(asked, result, hits, index)
