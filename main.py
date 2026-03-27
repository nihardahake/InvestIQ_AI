from fastapi import FastAPI
from routes.recommend import router

app = FastAPI(
    title="AlphaForge AI",
    version="1.0.0"
)

app.include_router(router)


@app.get("/")
def root():
    return {"status": "running"}