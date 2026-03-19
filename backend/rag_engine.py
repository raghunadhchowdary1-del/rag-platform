import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain.schema import Document
import tempfile

class RAGEngine:
    def __init__(self, api_key: str):
        os.environ["GOOGLE_API_KEY"] = api_key
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model="models/text-embedding-004",
            google_api_key=api_key,
            task_type="retrieval_document"
        )
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",
            temperature=0,
            google_api_key=api_key,
            convert_system_message_to_human=True
        )
        self.vectorstore = None
        self.splitter    = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200
        )

    def ingest_pdf(self, file_bytes: bytes, filename: str) -> int:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as f:
            f.write(file_bytes)
            tmp_path = f.name
        loader = PyPDFLoader(tmp_path)
        pages  = loader.load()
        chunks = self.splitter.split_documents(pages)
        if self.vectorstore is None:
            self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
        else:
            self.vectorstore.add_documents(chunks)
        os.unlink(tmp_path)
        return len(chunks)

    def ingest_text(self, text: str, source: str = "manual") -> int:
        doc    = Document(page_content=text, metadata={"source": source})
        chunks = self.splitter.split_documents([doc])
        if self.vectorstore is None:
            self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
        else:
            self.vectorstore.add_documents(chunks)
        return len(chunks)

    def query(self, question: str, k: int = 4) -> dict:
        if self.vectorstore is None:
            return {"answer": "No documents uploaded yet.", "sources": []}
        retriever = self.vectorstore.as_retriever(search_kwargs={"k": k})
        qa_chain  = RetrievalQA.from_chain_type(
            llm=self.llm, chain_type="stuff",
            retriever=retriever, return_source_documents=True
        )
        result  = qa_chain.invoke({"query": question})
        sources = list({doc.metadata.get("source", "unknown")
                       for doc in result.get("source_documents", [])})
        return {"answer": result["result"], "sources": sources}