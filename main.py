import uvicorn
from contextlib import asynccontextmanager
from fastapi import FastAPI
from schemas.question import QuestionRequest
from services.rag import RAG

rag = RAG()

@asynccontextmanager
async def lifespan(app: FastAPI):
    rag.load_from_pdf("document/EnterpriseOperations&ComplianceHandbook.pdf")
    yield

app = FastAPI(lifespan=lifespan)


@app.get("/")
def read_root():
    return {"Hello": "World"}


@app.post("/query")
def query(payload: QuestionRequest):
    answer = rag.ask(payload.question)
    return {
        "answer": answer
    }


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=9000, reload=True)
