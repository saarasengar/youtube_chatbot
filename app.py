
import streamlit as st
import os
from dotenv import load_dotenv
from urllib.parse import urlparse, parse_qs

from youtube_transcript_api import YouTubeTranscriptApi
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough,
    RunnableLambda
)
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

st.set_page_config(
    page_title="VideoMind - YouTube Chatbot",
    page_icon="🎬"
)

st.title("🎬 VideoMind")
st.subheader("Chat with any YouTube video")
st.write("Paste a YouTube link and ask questions about its content.")

def get_video_id(url):
    parsed_url = urlparse(url)

    if parsed_url.hostname in ["youtu.be", "www.youtu.be"]:
        return parsed_url.path.lstrip("/")

    if parsed_url.hostname and "youtube.com" in parsed_url.hostname:
        if parsed_url.path == "/watch":
            return parse_qs(parsed_url.query).get("v", [None])[0]

        if parsed_url.path.startswith(("/embed/", "/shorts/")):
            return parsed_url.path.split("/")[2]

    return None


def create_chain(video_url):
    video_id = get_video_id(video_url)

    if not video_id:
        raise ValueError("Please enter a valid YouTube URL.")

    transcript_list = YouTubeTranscriptApi().fetch(
        video_id,
        languages=["en"]
    )

    transcript = " ".join(
        chunk.text for chunk in transcript_list
    )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=200
    )

    chunks = splitter.create_documents([transcript])
    chunks = chunks[:10]

    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001"
    )

    vector_store = FAISS.from_documents(chunks, embeddings)

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.8-flash",
        temperature=0.2
    )

    prompt = PromptTemplate(
        template="""
        You are a helpful assistant.
        Answer ONLY from the provided transcript context.
        If the context is insufficient, just say you don't know.

        {context}
        Question: {question}
        """,
        input_variables=["context", "question"]
    )

    def format_docs(retrieved_docs):
        return "\n\n".join(
            doc.page_content for doc in retrieved_docs
        )

    parallel_chain = RunnableParallel({
        "context": retriever | RunnableLambda(format_docs),
        "question": RunnablePassthrough()
    })

    main_chain = (
        parallel_chain
        | prompt
        | llm
        | StrOutputParser()
    )

    return main_chain


video_url = st.text_input("Enter YouTube video URL")

if st.button("Process Video"):
    if not os.getenv("GOOGLE_API_KEY"):
        st.error("Google API key not found. Check your .env file.")

    elif not video_url.strip():
        st.warning("Please enter a YouTube URL.")

    else:
        try:
            with st.spinner("Processing video... Please wait."):
                st.session_state.chain = create_chain(video_url)

            st.session_state.messages = []
            st.success("Video processed successfully! You can now ask questions.")

        except Exception as e:
            st.error(f"Something went wrong: {e}")


if "messages" not in st.session_state:
    st.session_state.messages = []

if "chain" in st.session_state:

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    question = st.chat_input("Ask something about the video...")

    if question:
        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer = st.session_state.chain.invoke(question)
                st.write(answer)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })
