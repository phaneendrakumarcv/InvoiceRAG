import gradio as gr
from src.InvoiceParser import InvoiceParser
from src.VectorStore import VectorStore
from src.DocumentRetriever import DocumentRetriever
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate

# Initialize RAG pipeline once
INVOICE_PATH = (
    "/Users/phaneendrakumar/Library/Mobile Documents/com~apple~CloudDocs/"
    "Desktop/Projects/LLM/Invoice RAG/InvoiceRAG/Data/"
)

invoice_parser = InvoiceParser()
vectorstore = VectorStore(collection_name="invoices", persist_directory="data")
retriever = DocumentRetriever(vectorstore)
llm = ChatOpenAI(model="gpt-4o-mini")
prompt = PromptTemplate(
    template="""
You are a helpful assistant that can answer questions about the invoices.
Analyze the question and provide a detailed answer based on the context provided.
If you don't know the answer, say that you don't know. do not include any additional unrelated information for completeness
BE SPECIFIC AND CONCISE.

Context:
{context}

Question: {question}
""",
    input_variables=["context", "question"],
)

ensemble_retriever = None
chain = None


def chat(message, history):
    """Handle chat messages using the RAG pipeline."""
    global ensemble_retriever, chain
    # Handle both string and Gradio Message object
    text = (
        message.content if hasattr(message, "content") else str(message or "").strip()
    )
    if not text:
        return "Please enter a question about the invoices."

    docs = ensemble_retriever.invoke(text)
    context_str = "\n\n".join(doc.page_content for doc in docs)
    response = chain.invoke({"context": context_str, "question": text})
    return response.content


def setup_and_launch():
    """Load invoices into vectorstore, then launch the chat interface."""
    global ensemble_retriever, chain
    print("Loading invoices...")
    data = invoice_parser.get_invoice_data(INVOICE_PATH)
    vectorstore.add_documents(data)
    ensemble_retriever = retriever.retrieve_ensemble()
    chain = prompt | llm
    print("Invoices loaded. Starting chat interface...")

    demo = gr.ChatInterface(
        fn=chat,
        title="Invoice RAG Chat",
        description="Ask questions about your invoices. The assistant uses retrieved context to answer.",
        examples=[
            "What are the customer names in the invoices?",
            "Which invoices contain apple as a product?",
            "List the total amounts from the invoices.",
        ],
    )
    demo.launch()


if __name__ == "__main__":
    setup_and_launch()
