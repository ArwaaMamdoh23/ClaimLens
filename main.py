from fastapi import FastAPI
from fastapi.openapi.utils import get_openapi

from routes import router as evidence_router
from claim_workflow import workflow_router

app = FastAPI(title="ClaimLens API", version="0.1.0")
app.include_router(evidence_router)
app.include_router(workflow_router)



def custom_openapi():
    """Keep Swagger UI file inputs usable with this FastAPI/Pydantic OpenAPI output."""
    if app.openapi_schema:
        return app.openapi_schema

    schema = get_openapi(title=app.title, version=app.version, routes=app.routes)

    def mark_binary_uploads(value):
        if isinstance(value, dict):
            if value.get("type") == "string" and value.get("contentMediaType") == "application/octet-stream":
                value.pop("contentMediaType", None)
                value["format"] = "binary"
            for child in value.values():
                mark_binary_uploads(child)
        elif isinstance(value, list):
            for child in value:
                mark_binary_uploads(child)

    mark_binary_uploads(schema)
    app.openapi_schema = schema
    return schema


app.openapi = custom_openapi
