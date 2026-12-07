
import os
import io
import hashlib
import streamlit as st
import chromadb

from pypdf import PdfReader
from dotenv import load_dotenv
from google import genai
from sentence_transformers import SentenceTransformer


# Load environment variables
load_dotenv()


# Page configuration
st.set_page_config(
    page_title="PDF RAG Chatbot",
    layout="centered"
)


# Application title
st.title("PDF Question Answering Chatbot")

st.write(
    "Upload your PDF and ask questions about its content."
)


# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

if "active_pdf_hash" not in st.session_state:
    st.session_state.active_pdf_hash = None


# Load resources only once
@st.cache_resource
def load_resources():

    # Load embedding model
    model = SentenceTransformer(
        "all-MiniLM-L6-v2"
    )

    # Connect to ChromaDB
    db_client = chromadb.PersistentClient(
        path="./chroma_db"
    )

    # Connect to Gemini
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError(
            "Gemini API key not found! Check your .env file."
        )

    gemini_client = genai.Client(
        api_key=api_key
    )

    return model, db_client, gemini_client


# Initialize resources
try:

    model, db_client, gemini_client = load_resources()

    st.success("RAG system connected successfully!")

except Exception as e:

    st.error(f"Error connecting RAG system: {e}")

    st.stop()


# PDF Upload section
st.subheader("Upload Your PDF")

uploaded_file = st.file_uploader(
    "Choose a PDF file",
    type=["pdf"]
)


if uploaded_file is not None:

    try:

        # Read uploaded PDF bytes
        pdf_bytes = uploaded_file.getvalue()

        # Generate unique PDF ID
        pdf_hash = hashlib.sha256(
            pdf_bytes
        ).hexdigest()[:16]


        # Reset chat if a different PDF is uploaded
        if st.session_state.active_pdf_hash != pdf_hash:

            st.session_state.messages = []

            st.session_state.active_pdf_hash = pdf_hash


        # Read PDF
        pdf_reader = PdfReader(
            io.BytesIO(pdf_bytes)
        )


        # Extract text from PDF
        pdf_text = ""

        for page in pdf_reader.pages:

            extracted_text = page.extract_text()

            if extracted_text:

                pdf_text += extracted_text + "\n"


        # Check extracted text
        if not pdf_text.strip():

            st.warning(
                "No readable text found in this PDF."
            )

            st.stop()


        st.success(
            f"PDF uploaded successfully: {uploaded_file.name}"
        )


        # PDF Information
        with st.expander("PDF Information"):

            st.write(
                "File Name:",
                uploaded_file.name
            )

            st.write(
                "File Size:",
                round(len(pdf_bytes) / 1024, 2),
                "KB"
            )

            st.write(
                "Total Pages:",
                len(pdf_reader.pages)
            )

            st.write(
                "Total Characters:",
                len(pdf_text)
            )


        # Text Chunking
        chunk_size = 500

        chunk_overlap = 50

        chunks = []

        start = 0

        while start < len(pdf_text):

            end = start + chunk_size

            chunk = pdf_text[start:end]

            chunks.append(chunk)

            start = end - chunk_overlap


        st.write(
            "Total Chunks:",
            len(chunks)
        )


        # Create separate collection for each PDF
        collection_name = f"pdf_{pdf_hash}"

        upload_collection = db_client.get_or_create_collection(
            name=collection_name
        )


        # Generate and store embeddings
        if upload_collection.count() == 0:

            with st.spinner(
                "Generating embeddings and storing PDF..."
            ):

                embeddings = model.encode(chunks)

                upload_collection.upsert(

                    ids=[
                        f"chunk_{i}"
                        for i in range(len(chunks))
                    ],

                    documents=chunks,

                    embeddings=embeddings.tolist()
                )


            st.success(
                "PDF embeddings stored in ChromaDB successfully!"
            )

        else:

            st.success(
                "PDF already indexed in ChromaDB!"
            )


        # Display database information
        st.caption(
            f"Stored PDF chunks: {upload_collection.count()}"
        )


        # Chat section
        st.divider()

        st.subheader("Chat with Your PDF")


        # Clear Chat button
        if st.button("Clear Chat"):

            st.session_state.messages = []

            st.rerun()


        # Display previous chat messages
        for message in st.session_state.messages:

            with st.chat_message(message["role"]):

                st.write(message["content"])


        # Chat input
        question = st.chat_input(
            "Ask something about your PDF..."
        )


        # Generate answer
        if question:

            # Save user question
            st.session_state.messages.append({

                "role": "user",

                "content": question

            })


            with st.chat_message("user"):

                st.write(question)


            # Generate assistant response
            with st.chat_message("assistant"):

                with st.spinner(
                    "Searching PDF and generating answer..."
                ):

                    # Generate question embedding
                    question_embedding = model.encode(
                        question
                    ).tolist()


                    # Retrieve relevant chunks
                    results = upload_collection.query(

                        query_embeddings=[
                            question_embedding
                        ],

                        n_results=min(
                            3,
                            upload_collection.count()
                        )

                    )


                    # Get retrieved documents
                    documents = results["documents"][0]


                    # Prepare context
                    context = "\n\n".join(
                        documents
                    )


                    # Create prompt
                    prompt = f"""
                    You are a helpful PDF Question Answering Assistant.

                    Answer the question using ONLY the information
                    provided in the context below.

                    Do not use outside knowledge.

                    If the answer is not available in the context,
                    say:

                    "The information is not available in the PDF."

                    Context:
                    {context}

                    Question:
                    {question}

                    Answer:
                    """


                    # Generate answer using Gemini
                    response = gemini_client.models.generate_content(

                        model="gemini-3.5-flash-lite",

                        contents=prompt

                    )


                    answer = response.text or (
                        "The information is not available in the PDF."
                    )


                    # Display answer
                    st.write(answer)


                    # Display retrieved sources
                    with st.expander(
                        "View Retrieved Sources"
                    ):

                        for i, document in enumerate(documents):

                            st.markdown(
                                f"**Source {i + 1}**"
                            )

                            st.write(document)

                            st.divider()


            # Save assistant response
            st.session_state.messages.append({

                "role": "assistant",

                "content": answer

            })


    except Exception as e:

        st.error(
            f"Error processing PDF: {e}"
        )


else:

    st.info(
        "Please upload a PDF to start chatting."
    )
