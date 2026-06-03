from pinecone import Pinecone
from core.config import Config

pinecone = Pinecone(api_key=Config.PINECONE_API_KEY)

index = pinecone.Index(Config.PINECONE_INDEX)