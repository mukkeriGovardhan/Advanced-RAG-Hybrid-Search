import streamlit as st

from eval import run_tests, score_answer
from rag import answer, build_index, load_chunks, retrieve

st.title("Ask your PDF")
mode = st.sidebar.selectbox("Retrieval", ["rerank", "hybrid", "dense", "bm25"])
pdf = st.file_uploader("Upload a PDF", type="pdf")

if pdf:
    # Re-index only when a different file is uploaded
    if st.session_state.get("file_id") != pdf.file_id:
        try:
            chunks = load_chunks(pdf)
            st.session_state.index = build_index(chunks)
        except ValueError as error:
            st.error(str(error))
            st.stop()
        st.session_state.chunks = chunks
        st.session_state.file_id = pdf.file_id
        st.session_state.pop("asked", None)

    index, chunks = st.session_state.index, st.session_state.chunks

    question = st.text_input("Your question")
    if question:
        # Keep the answer, so clicking a button does not generate a new one
        if st.session_state.get("asked") != (question, mode):
            hits = retrieve(question, index, chunks, mode=mode)
            st.session_state.result = (answer(question, hits), hits)
            st.session_state.asked = (question, mode)
        response, hits = st.session_state.result
        st.write(response)

        with st.expander("Retrieved sources"):
            for h in hits:
                st.markdown(f"**Page {h['page']}**")
                st.write(h["text"])

        if hits and st.button("Evaluate this answer"):
            with st.spinner("Scoring with RAGAS..."):
                scores = score_answer(question, response, hits)
            for column, (name, value) in zip(st.columns(len(scores)), scores.items()):
                column.metric(name, f"{value:.2f}")

    st.divider()
    st.caption("The full test uses questions about the SQL practice book.")
    if st.button("Run full RAGAS test"):
        with st.spinner("This can take several minutes..."):
            rows, averages = run_tests(index, chunks, mode)
        for column, (name, value) in zip(st.columns(len(averages)), averages.items()):
            column.metric(name, f"{value:.2f}")
        st.dataframe(rows)