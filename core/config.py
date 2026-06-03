from dotenv import load_dotenv
import os

load_dotenv()

class Config:
    PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
    PINECONE_INDEX = os.getenv("PINECONE_INDEX")
    OLLAMA_MODEL = os.getenv("OLLAMA_MODEL")
    EMBED_MODEL = os.getenv("EMBED_MODEL")