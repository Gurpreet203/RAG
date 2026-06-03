from typing import List
from services.embeddings import embeddings
from langchain_community.retrievers import BM25Retriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from services.re_ranker import re_ranker_model
from services.llm import llm
from services.vector_store import index
from langchain_core.runnables import (
    RunnableLambda,
    RunnablePassthrough
)
import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter

class RAG:
    def __init__(self):
        self.embeddings = embeddings
        self.llm = llm
        self.re_ranker_model = re_ranker_model
        self.index = index
        self.bm25 = None
        self.documents = []
        self.prompt = ChatPromptTemplate.from_template(
            """
            You are an enterprise AI assistant.

            Your primary responsibility is to answer questions using ONLY the provided document context.

            RULES:

            1. Greetings & Small Talk
            - If the user message is a simple greeting or casual conversation (e.g., "Hi", "Hello", "Good morning", "How are you?", "Thanks", "Bye"), respond naturally and briefly.
            - Do NOT mention documents for greetings or small talk.

            2. Document-Based Questions
            - For any question seeking information, answer ONLY from the provided context.
            - Do not use external knowledge.
            - Do not make assumptions or fill in missing information.
            - Do not invent facts.

            3. Insufficient Information
            - If the answer cannot be fully and directly derived from the context, respond EXACTLY with:

            I could not find the answer in the documents.

            - Do not add any explanation, apology, or extra text.

            4. Conflicting Information
            - If the context contains conflicting or unclear information and no definitive answer can be determined, respond EXACTLY with:

            I could not find the answer in the documents.

            5. Answer Style
            - Be concise, professional, and objective.
            - Base every factual statement on the provided context.

            Context:
            {context}

            Question:
            {question}

            Answer:
            """
        )
        self.chain = None

    def load_documents(self, documents: List[Document]):
        self.documents = documents
        self.bm25 = BM25Retriever.from_documents(documents)
        self.bm25.k = 5
        self._build_chain()

    def load_from_pdf(self, pdf_path: str):
        doc = pymupdf.open(pdf_path)
        full_text = "\n\n".join(page.get_text() for page in doc)
        splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
        chunks = splitter.split_text(full_text)
        documents = [Document(page_content=chunk) for chunk in chunks]
        self.load_documents(documents)

    def _pinecone_search(self, query: str):
        query_vector = self.embeddings.embed_query(query)
        results = self.index.query(
            vector=query_vector,
            top_k=5,
            include_metadata=True
        )

        matches = results.matches if hasattr(results, 'matches') else results['matches']
        docs = []
        for match in matches:
            metadata = match.metadata if hasattr(match, 'metadata') else match['metadata']
            docs.append(Document(
                page_content=metadata.get('text', ''),
                metadata=metadata
            ))

        return docs

    def _retrieve(self, query: str):
        semantic_docs = self._pinecone_search(query)
        bm25_docs = self.bm25.invoke(query) if self.bm25 is not None else []

        merged = semantic_docs + bm25_docs
        unique = {}
        for doc in merged:
            unique[doc.page_content] = doc

        return list(unique.values())

    def _rerank(self, data):
        question = data['question']
        docs = data['docs']

        if not docs:
            return {
                "question": question,
                "docs": []
            }

        pairs = [
            [question, doc.page_content]
            for doc in docs
        ]
        scores = self.re_ranker_model.predict(pairs)

        ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
        top_docs = [doc for doc, score in ranked[:5]]

        return {
            "question": question,
            "docs": top_docs
        }

    def _build_context(self, data):
        return {
            "question": data["question"],
            "context": "\n\n".join(
                doc.page_content
                for doc in data["docs"]
            )
        }

    def _build_chain(self):

        retrieval_chain = RunnableLambda(
            lambda question: {
                "question": question,
                "docs": self._retrieve(question)
            }
        )

        rerank_chain = RunnableLambda(self._rerank)
        context_chain = RunnableLambda(self._build_context)

        self.chain = retrieval_chain | rerank_chain | context_chain | self.prompt | self.llm

    def ask(self, question: str):
        if not self.chain:
            raise ValueError("No documents loaded. Please load documents before asking questions.")

        response = self.chain.invoke(question)
        return response.content
