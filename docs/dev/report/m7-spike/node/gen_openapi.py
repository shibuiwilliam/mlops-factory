import json, sys
from fastapi import FastAPI
from pydantic import BaseModel
class Health(BaseModel):
    status: str
    version: str
app = FastAPI(title="probe")
@app.get("/health", response_model=Health)
def health() -> Health: return Health(status="ok", version="0")
json.dump(app.openapi(), open(sys.argv[1], "w"), indent=1)
