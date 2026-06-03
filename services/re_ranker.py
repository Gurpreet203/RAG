from sentence_transformers import CrossEncoder
from core.config import Config

re_ranker_model = CrossEncoder("BAAI/bge-reranker-base")