from langchain_ollama import ChatOllama
from core.config import Config

llm = ChatOllama(model=Config.OLLAMA_MODEL, temperature=0)