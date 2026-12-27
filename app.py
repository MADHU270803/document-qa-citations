import streamlit as st

from ingest import extract_pages, split_pages
from memory import standalone_question
from rag import answer, pages_label
from store import build_store
from verify import check_citations

st.set_page_config(page_title="Document Q&A with Citations")
st.title("Document Q&A with Citations")

files = st.sidebar.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
if not files:
    st.info("Upload one or more PDFs in the sidebar to start.")
    st.stop()

# Rebuild the index only when the uploaded files change
key = tuple(f.file_id for f in files)
if st.session_state.get("key") != key:
    with st.spinner("Reading and indexing..."):
        pages = [p for f in files for p in extract_pages(f.getvalue(), f.name)]
        if not pages:
            st.error("No text found. Scanned PDFs are not supported.")
            st.stop()
        st.session_state.store = build_store(split_pages(pages))
        st.session_state.key = key
        st.session_state.history = []


def show(question, result):
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        if result["searched"] != question:
            st.caption(f"Searched for: {result['searched']}")
        st.write(result["answer"])
        for n, file, page in result["citations"]:
            st.caption(f"[{n}] {file}, {page}")
            for check in result["checks"]:
                if check["n"] != n:
                    continue
                if check["ok"]:
                    st.caption(f"Closest source sentence: \"{check['sentence']}\"")
                else:
                    reason = (f"number not in source: {', '.join(check['missing'])}"
                              if check["missing"] else "weak match")
                    st.warning(f"Check this citation ({reason}). Closest sentence: "
                               f"\"{check['sentence']}\"")
        with st.expander("Retrieved chunks"):
            for i, (doc, score) in enumerate(result["chunks"], start=1):
                st.markdown(f"**[{i}] {doc.metadata['file']}, "
                            f"{pages_label(doc.metadata)}** (score {score:.3f})")
                st.text(doc.page_content)
        st.caption(f"{result['latency']:.2f}s | ${result['cost']:.6f}")


for question, result in st.session_state.history:
    show(question, result)

if question := st.chat_input("Ask about your documents"):
    try:
        searched = standalone_question(question, st.session_state.history)
        result = answer(st.session_state.store, searched)
        result["searched"] = searched
        result["checks"] = (check_citations(result["answer"], result["chunks"])
                            if result["citations"] else [])
    except Exception as error:
        st.error(f"Could not get an answer: {error}")
    else:
        st.session_state.history.append((question, result))
        show(question, result)