# InvoiceRAG

A Retrieval-Augmented Generation (RAG) application for analyzing and querying invoice documents using AI.

## Features

- Parse PDF invoices using Docling
- Store invoice data in a vector database (ChromaDB)
- Query invoices using natural language
- Interactive chat interface powered by Gradio
- Uses OpenAI GPT-4o-mini for intelligent responses

## Prerequisites

- Python 3.13 or higher
- OpenAI API key

## Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/phaneendrakumarcv/InvoiceRAG.git
   cd InvoiceRAG
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
   Or using uv:
   ```bash
   uv sync
   ```

3. **Configure environment variables**
   
   Copy the example environment file and add your OpenAI API key:
   ```bash
   cp .env.example .env
   ```
   
   Edit `.env` and replace `your_openai_api_key_here` with your actual OpenAI API key:
   ```
   OPENAI_API_KEY=sk-...
   ```
   
   Get your API key from [OpenAI Platform](https://platform.openai.com/api-keys)

4. **Prepare your invoice data**
   
   Place your PDF invoices in the `Data/` directory (or update the `INVOICE_PATH` in `main.py`)

5. **Run the application**
   ```bash
   python main.py
   ```

## Usage

Once the application starts:
1. The system will load and process all PDF invoices from the data directory
2. A Gradio web interface will launch in your browser
3. Ask questions about your invoices in natural language

### Example Questions

- "What are the customer names in the invoices?"
- "Which invoices contain apple as a product?"
- "List the total amounts from the invoices."

## Project Structure

- `main.py` - Main application entry point and Gradio interface
- `src/InvoiceParser/` - PDF invoice parsing using Docling
- `src/VectorStore/` - Vector database management with ChromaDB
- `src/DocumentRetriever/` - Document retrieval logic
- `src/LLM/` - Language model utilities
- `Data/` - Invoice PDF storage directory

## Dependencies

See `requirements.txt` or `pyproject.toml` for a complete list of dependencies.

## License

This project is open source. Please check the repository for license information.
