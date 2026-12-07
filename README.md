
# PDF RAG Chatbot

An AI-powered PDF Question Answering Chatbot built using Retrieval-Augmented Generation (RAG).

Users can upload PDF documents and ask questions based on their content. The application retrieves relevant text chunks from the uploaded PDF and uses Google Gemini to generate answers.

## Features

- Upload PDF documents
- Extract text from PDF files
- Split text into smaller chunks
- Generate text embeddings using Sentence Transformers
- Store embeddings in ChromaDB
- Retrieve relevant information using semantic search
- Generate answers using Google Gemini
- Maintain chat history
- Clear chat history
- View retrieved source documents
- Support multiple PDF documents

## Technologies Used

- Python
- Streamlit
- ChromaDB
- Sentence Transformers
- Google Gemini API
- PyPDF

## Project Structure

rag project/
│
├── data/
├── app.py
├── streamlit_app.py
├── README.md
├── requirements.txt
├── .env
├── .gitignore
└── chroma_db/

## Installation and Setup

### 1. Clone the repository

git clone YOUR_GITHUB_REPOSITORY_URL

### 2. Open the project folder

cd rag-project

### 3. Create a virtual environment

python -m venv venv

### 4. Activate the environment

Windows PowerShell:

venv\Scripts\Activate.ps1

### 5. Install dependencies

pip install -r requirements.txt

### 6. Configure Gemini API Key

Create a `.env` file in the project folder.

Add:

GEMINI_API_KEY=your_gemini_api_key

### 7. Run the application

streamlit run streamlit_app.py

## How It Works

1. User uploads a PDF document.
2. The application extracts text from the PDF.
3. Extracted text is divided into smaller chunks.
4. Sentence Transformers converts chunks into embeddings.
5. ChromaDB stores the embeddings and text.
6. User asks a question.
7. ChromaDB retrieves relevant chunks.
8. Gemini generates an answer using the retrieved context.

## AI Model

Embedding Model: all-MiniLM-L6-v2

Generative Model: gemini-3.5-flash-lite

## Future Improvements

- Better document relevance filtering
- PDF page citations
- Support for more document formats
- Improved conversation management
- Cloud deployment

## Author

Geetika Sharma
