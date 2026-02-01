import os
from docling.document_converter import DocumentConverter
from dotenv import load_dotenv


load_dotenv()


converter = DocumentConverter()


class InvoiceParser:
    def __init__(self):
        self.parser = converter

    def get_invoice_data(self, invoice_path: str):
        docs = {}
        for file in os.listdir(invoice_path):
            if file.endswith(".pdf"):
                print(f"Converting {file} to text")
                documents = self.parser.convert(f"{invoice_path}/{file}")
                docs[file] = documents.document.export_to_markdown()
        return docs
