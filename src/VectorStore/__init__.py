from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()

# LangChain Chroma auto-creates/connects to the collection on init
# Use LangChain embeddings throughout—don't mix with raw chromadb EmbeddingFunction


class VectorStore:
    def __init__(
        self,
        collection_name: str,
        persist_directory: str,
    ):
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.embedding_function = OpenAIEmbeddings()
        self.vectorstore = Chroma(
            persist_directory=self.persist_directory,
            embedding_function=self.embedding_function,
            collection_name=self.collection_name,
        )

    def get_vectorstore(self):
        return self.vectorstore

    def create_chunks(self, document: str):
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.split_text(document)
        return chunks

    def add_documents(self, documents: dict):
        vectorstore = self.get_vectorstore()
        for file, document in documents.items():
            try:
                existing = vectorstore._collection.get(ids=[f"{file}_0"], include=[])
                if existing and existing["ids"]:
                    print(f"{file} already exists in collection")
                    continue
            except Exception:
                pass
            print(f"Adding {file} to collection")
            chunks = self.create_chunks(document)
            vectorstore.add_documents(
                [
                    Document(page_content=chunk, metadata={"id": file})
                    for chunk in chunks
                ],
                ids=[f"{file}_{i}" for i in range(len(chunks))],
            )
            print(f"Added {file} to collection")

    def get_retriever(self):
        return self.get_vectorstore().as_retriever(search_type="similarity")
