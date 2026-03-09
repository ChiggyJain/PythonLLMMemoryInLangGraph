# Python LLM Memory in LangGraph

A learning project demonstrating the implementation of Long-Term Memory (LTM) in LangGraph applications. This repository explores different approaches to memory management in AI agents, from basic in-memory storage to persistent PostgreSQL-based storage.

## Overview

This project covers:
- **Basics of Memory Stores**: Understanding LangGraph's memory concepts with and without embeddings
- **Memory Implementation**: Integrating memory into chatbots for personalized responses
- **Persistent Storage**: Using PostgreSQL for durable, long-term memory storage

The code demonstrates how to create AI assistants that can remember user preferences, context, and details across conversations, making interactions more personalized and relevant.

## Features

- **In-Memory Store**: Fast, temporary memory storage for development and testing
- **Semantic Search**: Embedding-based memory retrieval for relevant context
- **Structured Memory Extraction**: Automated extraction of user details using LLMs
- **Persistent Storage**: PostgreSQL integration for production-ready memory persistence
- **Personalized Responses**: Chatbots that adapt based on stored user information

## Installation

1. Clone this repository:
   ```bash
   git clone <repository-url>
   cd PythonLLMMemoryInLangGraph
   ```

2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Set up environment variables:
   - Copy `.env.example` to `.env` (if exists) or create `.env`
   - Add your OpenAI API key: `OPENAI_API_KEY=your_key_here`
   - For PostgreSQL examples, add database connection: `DATABASE_URL=postgresql://user:password@localhost:5432/dbname`

## Usage

Run the Python files in sequence to understand the progression:

### 1. Memory Basics (`6_ltm_basics.py`)
Learn the fundamentals of LangGraph's memory stores:
```bash
python 6_ltm_basics.py
```
- Creating in-memory stores
- Adding and retrieving memories
- Semantic search with embeddings

### 2. Memory Implementation (`7_ltm_implementation.py`)
See memory integrated into a chatbot:
```bash
python 7_ltm_implementation.py
```
- Reading memories for personalized responses
- Writing new memories based on user input
- Structured memory extraction using LLMs

### 3. PostgreSQL Memory (`8_ltm_postgres.py`)
Experience persistent memory storage:
```bash
python 8_ltm_postgres.py
```
- Setting up PostgreSQL store
- Persistent memory across sessions
- Production-ready memory management

## Project Structure

- `6_ltm_basics.py` - Introduction to memory stores and semantic search
- `7_ltm_implementation.py` - Complete chatbot with memory capabilities
- `8_ltm_postgres.py` - Persistent memory using PostgreSQL
- `requirements.txt` - Python dependencies
- `.env` - Environment variables (API keys, database URLs)

## Dependencies

Key libraries used:
- **LangGraph**: For building AI agent graphs with memory
- **LangChain**: LLM integration and utilities
- **OpenAI**: Embedding models and chat completion
- **PostgreSQL**: Persistent storage backend
- **Pydantic**: Data validation and structured outputs

## Learning Outcomes

By working through this project, you'll understand:
- How to implement memory in LangGraph applications
- The difference between temporary and persistent storage
- Semantic search for relevant memory retrieval
- Structured data extraction from user conversations
- Database integration for scalable AI systems

