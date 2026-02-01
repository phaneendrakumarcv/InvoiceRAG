from src.VectorStore import VectorStore
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.documents import Document


class DocumentRetriever:
    def __init__(self, vectorstore: VectorStore, k: int = 15):
        self.vectorstore = vectorstore
        self.k = k

    def retrieve(self):
        retriever = self.vectorstore.get_retriever()
        return retriever

    def retrieve_bm25(self):
        vectorstore = self.vectorstore.get_vectorstore()
        total_count = vectorstore._collection.count()
        all_data = vectorstore._collection.get(
            limit=total_count, include=["documents", "metadatas"]
        )
        documents_list = all_data.get("documents", [])
        metadatas_list = all_data.get("metadatas", [])
        all_documents = [
            Document(
                page_content=doc if isinstance(doc, str) else str(doc),
                metadata=meta or {},
            )
            for doc, meta in zip(documents_list, metadatas_list)
        ]
        retriever = BM25Retriever.from_documents(all_documents)
        retriever.k = self.k
        return retriever

    def retrieve_ensemble(self):
        vector_retriever = self.retrieve()
        bm25_retriever = self.retrieve_bm25()
        ensemble_retriever = EnsembleRetriever(
            retrievers=[vector_retriever, bm25_retriever],
            weights=[0.5, 0.5],
        )
        return ensemble_retriever
