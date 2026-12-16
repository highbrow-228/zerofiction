# Third-party imports
from fastapi import FastAPI


app = FastAPI(title="zerofiction")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
