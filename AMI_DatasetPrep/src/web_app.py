"""Serve MeetingAI frontend and API from one local origin."""

from pathlib import Path

from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.backend import app


FRONTEND_ROOT = (
    Path(__file__).resolve().parents[1] / "frontend"
)

for name in ["index.html", "style.css", "app.js"]:
    if not (FRONTEND_ROOT / name).is_file():
        raise FileNotFoundError(
            f"Missing frontend file: {name}"
        )


app.mount(
    "/static",
    StaticFiles(directory=str(FRONTEND_ROOT)),
    name="static",
)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(
        FRONTEND_ROOT / "index.html",
        media_type="text/html",
    )