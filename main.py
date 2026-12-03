from fastapi import FastAPI

from routes import auth_router, router as evidence_router

app = FastAPI(title="ClaimLens API", version="0.1.0")
app.include_router(auth_router)
app.include_router(evidence_router)
