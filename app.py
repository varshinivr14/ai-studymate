import fitz                      # PyMuPDF
import pandas as pd
import streamlit as st

from backend import (NOT_FOUND_MSG, answer_question, chunk_pages,
                     generate_quiz, generate_summary, index_chunks)
from db import get_attempts, get_topic_stats, init_db, save_attempt

st.set_page_config(page_title="AI StudyMate", layout="wide")
init_db()                         # creates the SQLite tables on first run

WEAK_BELOW = 60                   # a topic under 60% is a weak area

# ---------- Memory between clicks ----------
# Streamlit re-runs this whole file on every click, so we keep
# data we need to remember inside st.session_state.
defaults = {
    "pages": [],
    "file_name": None,
    "n_chunks": 0,
    "chat": [],
    "summary": "",
    "quiz": [],
    "quiz_id": 0,
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# ---------- Sidebar: upload, process, status ----------
st.sidebar.title("AI StudyMate")
uploaded = st.sidebar.file_uploader("Upload a study PDF", type="pdf")

if st.sidebar.button("Process document", disabled=uploaded is None):
    try:
        with st.spinner("Reading the PDF and building the search index..."):
            # Step 1: extract text page by page (PyMuPDF)
            doc = fitz.open(stream=uploaded.read(), filetype="pdf")
            pages = [
                {"file": uploaded.name, "page": i + 1, "text": page.get_text()}
                for i, page in enumerate(doc)
            ]
            # Steps 2-4: chunk -> embed -> store in ChromaDB
            n_chunks = index_chunks(chunk_pages(pages))

            st.session_state.pages = pages
            st.session_state.file_name = uploaded.name
            st.session_state.n_chunks = n_chunks
            st.session_state.chat = []
            st.session_state.summary = ""
            st.session_state.quiz = []
    except Exception as e:
        st.sidebar.error(f"Could not process the document: {e}")

if st.session_state.file_name:
    st.sidebar.success(f"Ready: {st.session_state.file_name} "
                       f"({len(st.session_state.pages)} pages)")
    st.sidebar.caption(f"{st.session_state.n_chunks} chunks stored in ChromaDB")
elif uploaded is not None:
    st.sidebar.info(f"Selected: {uploaded.name}. Click 'Process document'.")
else:
    st.sidebar.warning("No document uploaded yet.")

# ---------- Main page ----------
st.title("AI StudyMate")
tab_chat, tab_summary, tab_quiz, tab_progress = st.tabs(
    ["Chat Q&A", "Summary", "Quiz", "Progress"]
)

# ---------- 1. Chat Q&A tab (RAG) ----------
with tab_chat:
    st.caption("Answers come only from your uploaded PDF.")

    for msg in st.session_state.chat:
        with st.chat_message(msg["role"]):
            st.write(msg["text"])
            if msg.get("sources"):
                page_list = ", ".join(str(s["page"]) for s in msg["sources"])
                st.info(f"Source: {msg['sources'][0]['file']}, page {page_list}")

    question = st.chat_input("Ask a question about your PDF")
    if question:
        st.session_state.chat.append({"role": "user", "text": question})
        if not st.session_state.pages:
            reply = {"role": "assistant",
                     "text": "Please upload and process a PDF first."}
        else:
            try:
                with st.spinner("Searching your notes..."):
                    result = answer_question(question, st.session_state.file_name)
                reply = {"role": "assistant", "text": result["answer"],
                         "sources": result["sources"]}
            except Exception as e:
                reply = {"role": "assistant", "text": f"Something went wrong: {e}"}
        st.session_state.chat.append(reply)
        st.rerun()

# ---------- 2. Summary tab ----------
with tab_summary:
    if st.button("Generate summary"):
        if not st.session_state.pages:
            st.warning("Please upload and process a PDF first.")
        else:
            try:
                with st.spinner("Writing the summary..."):
                    st.session_state.summary = generate_summary(st.session_state.pages)
            except Exception as e:
                st.error(f"Could not generate the summary: {e}")
    if st.session_state.summary:
        st.markdown(st.session_state.summary)

# ---------- 3. Quiz tab ----------
with tab_quiz:
    if st.button("Generate quiz"):
        if not st.session_state.pages:
            st.warning("Please upload and process a PDF first.")
        else:
            try:
                with st.spinner("Creating questions from your notes..."):
                    st.session_state.quiz = generate_quiz(st.session_state.pages, n=5)
                    st.session_state.quiz_id += 1   # new keys = fresh, empty answers
            except Exception as e:
                st.error(f"Could not generate the quiz: {e}")

    quiz = st.session_state.quiz
    if quiz:
        with st.form("quiz_form"):
            answers = []
            for i, item in enumerate(quiz):
                choice = st.radio(f"Q{i + 1}. {item['question']}", item["options"],
                                  index=None,
                                  key=f"quiz_{st.session_state.quiz_id}_{i}")
                answers.append(choice)
            submitted = st.form_submit_button("Submit answers")

        if submitted:
            if None in answers:
                st.warning("Please answer every question before submitting.")
            else:
                results = [
                    {"topic": item["topic"], "question": item["question"],
                     "correct": a == item["answer"]}
                    for a, item in zip(answers, quiz)
                ]
                score = save_attempt(st.session_state.file_name, results)
                st.metric("Your score", f"{score} / {len(quiz)}")
                for i, (a, item) in enumerate(zip(answers, quiz)):
                    page_note = f" (page {item['page']})" if item.get("page") else ""
                    if a == item["answer"]:
                        st.success(f"Q{i + 1}: correct{page_note}")
                    else:
                        st.error(f"Q{i + 1}: wrong. Correct answer: "
                                 f"{item['answer']}{page_note}")

# ---------- 4. Progress dashboard (from SQLite) ----------
with tab_progress:
    attempts = get_attempts()
    if not attempts:
        st.info("No quizzes taken yet. Take a quiz and your progress will appear here.")
    else:
        df = pd.DataFrame(attempts, columns=["id", "file", "taken_at", "score", "total"])
        df["Score (%)"] = (df["score"] / df["total"] * 100).round(0)
        df["Quiz"] = [f"Quiz {i + 1}" for i in range(len(df))]

        topic_rows = get_topic_stats()
        tdf = pd.DataFrame(topic_rows, columns=["Topic", "correct", "total"])
        tdf["Score (%)"] = (tdf["correct"] / tdf["total"] * 100).round(0)

        c1, c2, c3 = st.columns(3)
        c1.metric("Topics covered", len(tdf))
        c2.metric("Quizzes taken", len(df))
        c3.metric("Average score", f"{df['Score (%)'].mean():.0f}%")

        st.subheader("Quiz scores")
        st.line_chart(df.set_index("Quiz")[["Score (%)"]])

        st.subheader("Topics by score")
        st.bar_chart(tdf.set_index("Topic")[["Score (%)"]])

        st.subheader("Weak areas")
        weak = tdf[tdf["Score (%)"] < WEAK_BELOW].sort_values("Score (%)")
        if weak.empty:
            st.success("No weak areas yet. Keep practising!")
        for _, row in weak.iterrows():
            st.warning(f"{row['Topic']}: {row['Score (%)']:.0f}% correct. Practise more.")
