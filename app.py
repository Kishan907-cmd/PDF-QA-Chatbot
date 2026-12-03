from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

import streamlit as st
import tempfile
import os
import uuid
import sqlite3

os.environ["GOOGLE_API_KEY"] = "AQ.Ab8RN6I370E19xo2Ohz3ouyPypVRK7kUGwdMT-96pI9qL5D7mw"   # local testing only
   # local testing only

st.set_page_config(page_title="PDF Q&A Chatbot")
st.title("PDF Q&A Chatbot")

DB_PATH = "chat_history.db"


# ---------- database helpers ----------
def run_db(query, params=()):
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.execute(query, params)
        conn.commit()
    finally:
        conn.close()


def init_db():
    run_db("""CREATE TABLE IF NOT EXISTS chat_sessions (
                  chat_id TEXT PRIMARY KEY,
                  title TEXT)""")
    run_db("""CREATE TABLE IF NOT EXISTS chat_messages (
                  id INTEGER PRIMARY KEY AUTOINCREMENT,
                  chat_id TEXT,
                  role TEXT,
                  content TEXT)""")


def load_chats():
    conn = sqlite3.connect(DB_PATH)
    chats = {}
    try:
        for chat_id, title in conn.execute("SELECT chat_id, title FROM chat_sessions"):
            msgs = conn.execute(
                "SELECT role, content FROM chat_messages WHERE chat_id = ? ORDER BY id",
                (chat_id,),
            ).fetchall()
            chats[chat_id] = {
                "title": title,
                "messages": [{"role": r, "content": c} for r, c in msgs],
                "chain": None,   # PDF index is not saved, re-upload to continue
            }
    finally:
        conn.close()
    return chats


def save_message(chat_id, role, content):
    run_db("INSERT INTO chat_messages (chat_id, role, content) VALUES (?, ?, ?)",
           (chat_id, role, content))


def delete_chat_db(chat_id):
    run_db("DELETE FROM chat_messages WHERE chat_id = ?", (chat_id,))
    run_db("DELETE FROM chat_sessions WHERE chat_id = ?", (chat_id,))


# ---------- RAG ----------
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def build_chain(pdf):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp:
        temp.write(pdf.getvalue())
        pdf_path = temp.name

    pages = PyPDFLoader(pdf_path).load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(pages)

    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=f"pdf_{uuid.uuid4().hex}",
    )
    retriever = db.as_retriever(search_kwargs={"k": 3})

    prompt = ChatPromptTemplate.from_template("""
    Answer using only the given context.
    If the answer is not in the context, say "I couldn't find that in the document."

    Context: {context}
    Question: {question}
    Answer:
    """)

    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    os.remove(pdf_path)
    return chain


# ---------- session state ----------
init_db()
if "chats" not in st.session_state:
    st.session_state.chats = load_chats()
if "current_chat" not in st.session_state:
    st.session_state.current_chat = None

# ---------- sidebar ----------
st.sidebar.title("Chats")

if st.sidebar.button("➕ New Chat"):
    cid = str(uuid.uuid4())
    st.session_state.chats[cid] = {"title": "New Chat", "messages": [], "chain": None}
    run_db("INSERT INTO chat_sessions (chat_id, title) VALUES (?, ?)", (cid, "New Chat"))
    st.session_state.current_chat = cid
    st.rerun()

for cid, chat in list(st.session_state.chats.items()):
    col1, col2 = st.sidebar.columns([4, 1])
    if col1.button(chat["title"], key=f"open_{cid}"):
        st.session_state.current_chat = cid
        st.rerun()
    if col2.button("🗑️", key=f"del_{cid}"):
        del st.session_state.chats[cid]
        delete_chat_db(cid)
        if st.session_state.current_chat == cid:
            st.session_state.current_chat = None
        st.rerun()

# ---------- main area ----------
cid = st.session_state.current_chat
if cid is None:
    st.info("Click **New Chat** in the sidebar, or open an old chat.")
    st.stop()

chat = st.session_state.chats[cid]

if chat["chain"] is None:
    if chat["messages"]:
        st.warning("Upload the PDF again to continue this chat.")
    pdf = st.file_uploader("Upload PDF", type="pdf", key=f"pdf_{cid}")
    if pdf and st.button("Process PDF", key=f"process_{cid}"):
        with st.spinner("Processing PDF..."):
            chat["chain"] = build_chain(pdf)
            if not chat["messages"]:
                chat["title"] = pdf.name[:20]
                run_db("UPDATE chat_sessions SET title = ? WHERE chat_id = ?",
                       (chat["title"], cid))
        st.rerun()
else:
    st.caption(f"Document: {chat['title']}")

for msg in chat["messages"]:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

if chat["chain"] is not None:
    if question := st.chat_input("Ask a question about the PDF"):
        chat["messages"].append({"role": "user", "content": question})
        save_message(cid, "user", question)
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            try:
                answer = chat["chain"].invoke(question)
            except Exception as e:
                answer = f"Something went wrong: {e}"
            st.write(answer)
        chat["messages"].append({"role": "assistant", "content": answer})
        save_message(cid, "assistant", answer)