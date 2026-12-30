import fitz                      # PyMuPDF
import pandas as pd
import streamlit as st

st.set_page_config(page_title="AI StudyMate", layout="wide")

# ---------- Memory between clicks ----------
# Streamlit re-runs this whole file on every click, so we keep
# data we need to remember inside st.session_state.
if "pages" not in st.session_state:
    st.session_state.pages = []
if "file_name" not in st.session_state:
    st.session_state.file_name = None
if "chat" not in st.session_state:
    st.session_state.chat = []
if "summary" not in st.session_state:
    st.session_state.summary = ""

# ---------- Dummy data (will be replaced by the backend later) ----------
QUIZ = [
    {"q": "What does RDD stand for in Spark?",
     "options": ["Resilient Distributed Dataset", "Random Data Driver", "Rapid Data Document"],
     "answer": "Resilient Distributed Dataset", "topic": "Spark basics"},
    {"q": "Which language is used with PySpark?",
     "options": ["Java only", "Python", "C only"],
     "answer": "Python", "topic": "PySpark"},
    {"q": "What does ETL stand for?",
     "options": ["Extract, Transform, Load", "Edit, Test, Launch", "Enter, Track, Log"],
     "answer": "Extract, Transform, Load", "topic": "ETL"},
]

# ---------- 1. Sidebar: upload, process, status ----------
st.sidebar.title("AI StudyMate")
uploaded = st.sidebar.file_uploader("Upload a study PDF", type="pdf")

if st.sidebar.button("Process document", disabled=uploaded is None):
    with st.spinner("Reading the PDF..."):
        doc = fitz.open(stream=uploaded.read(), filetype="pdf")
        st.session_state.pages = [
            {"file": uploaded.name, "page": i + 1, "text": page.get_text()}
            for i, page in enumerate(doc)
        ]
        st.session_state.file_name = uploaded.name
        st.session_state.chat = []
        st.session_state.summary = ""

if st.session_state.file_name:
    st.sidebar.success(f"Ready: {st.session_state.file_name} "
                       f"({len(st.session_state.pages)} pages)")
elif uploaded is not None:
    st.sidebar.info(f"Selected: {uploaded.name}. Click 'Process document'.")
else:
    st.sidebar.warning("No document uploaded yet.")

# ---------- Main page ----------
st.title("AI StudyMate")
tab_chat, tab_summary, tab_quiz, tab_progress = st.tabs(
    ["Chat Q&A", "Summary", "Quiz", "Progress"]
)

# ---------- 2. Chat Q&A tab ----------
with tab_chat:
    st.caption("Answers come only from your uploaded PDF.")

    for msg in st.session_state.chat:
        with st.chat_message(msg["role"]):
            st.write(msg["text"])
            if "source" in msg:
                st.info(f"Source: {msg['source']['file']}, page {msg['source']['page']}")

    question = st.chat_input("Ask a question about your PDF")
    if question:
        st.session_state.chat.append({"role": "user", "text": question})
        if not st.session_state.pages:
            reply = {"role": "assistant",
                     "text": "Please upload and process a PDF first."}
        else:
            first = st.session_state.pages[0]
            reply = {"role": "assistant",
                     "text": "This is a placeholder answer. The real answer "
                             "will come from your PDF after backend integration.",
                     "source": {"file": first["file"], "page": first["page"]}}
        st.session_state.chat.append(reply)
        st.rerun()

# ---------- 3. Summary tab ----------
with tab_summary:
    if st.button("Generate summary"):
        if st.session_state.file_name:
            st.session_state.summary = (
                f"### Summary of {st.session_state.file_name}\n"
                "- Dummy point 1: main idea of the notes\n"
                "- Dummy point 2: key terms and definitions\n"
                "- Dummy point 3: important examples"
            )
        else:
            st.warning("Please upload and process a PDF first.")
    if st.session_state.summary:
        st.markdown(st.session_state.summary)

# ---------- 4. Quiz tab ----------
with tab_quiz:
    st.write("Sample questions (dummy data).")
    with st.form("quiz_form"):
        answers = []
        for i, item in enumerate(QUIZ):
            choice = st.radio(f"Q{i + 1}. {item['q']}", item["options"],
                              index=None, key=f"quiz_{i}")
            answers.append(choice)
        submitted = st.form_submit_button("Submit answers")

    if submitted:
        score = sum(1 for a, item in zip(answers, QUIZ) if a == item["answer"])
        st.metric("Your score", f"{score} / {len(QUIZ)}")
        for i, (a, item) in enumerate(zip(answers, QUIZ)):
            if a == item["answer"]:
                st.success(f"Q{i + 1}: correct")
            else:
                st.error(f"Q{i + 1}: wrong. Correct answer: {item['answer']}")

# ---------- 5. Progress dashboard ----------
with tab_progress:
    c1, c2, c3 = st.columns(3)
    c1.metric("Topics covered", 5)
    c2.metric("Quizzes taken", 3)
    c3.metric("Average score", "68%")

    st.subheader("Quiz scores")
    scores = pd.DataFrame({"Quiz": ["Quiz 1", "Quiz 2", "Quiz 3"],
                           "Score (%)": [55, 70, 80]}).set_index("Quiz")
    st.line_chart(scores)

    st.subheader("Topics by score")
    topics = pd.DataFrame({"Topic": ["Spark basics", "PySpark", "ETL", "MLlib"],
                           "Score (%)": [85, 70, 40, 30]}).set_index("Topic")
    st.bar_chart(topics)

    st.subheader("Weak areas")
    weak = topics[topics["Score (%)"] < 50]
    for topic in weak.index:
        st.warning(f"{topic}: practise more")