from langchain_ollama import OllamaEmbeddings
from core.config import Config

embeddings = OllamaEmbeddings(model=Config.EMBED_MODEL)