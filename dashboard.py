import os
import json
import asyncio
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sse_starlette.sse import EventSourceResponse
import uvicorn

app = FastAPI(title="AutoResearch-Agents Dashboard")

# Ensure templates dir exists
os.makedirs("templates", exist_ok=True)
templates = Jinja2Templates(directory="templates")

LOG_FILE = "experiment_log.jsonl"


def get_latest_experiments():
    """Read the experiment log file and return all experiments."""
    experiments = []
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        experiments.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    return experiments


@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    """Serve the main dashboard UI."""
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/api/experiments")
async def api_experiments():
    """Return the full history of experiments for initial load."""
    return {"experiments": get_latest_experiments()}


@app.get("/api/stream")
async def api_stream(request: Request):
    """
    Server-Sent Events (SSE) endpoint.
    Watches the log file for new lines and streams them to the browser.
    """
    async def event_generator():
        # Keep track of file size to only read new data
        last_size = 0
        if os.path.exists(LOG_FILE):
            last_size = os.path.getsize(LOG_FILE)
            
        while True:
            if await request.is_disconnected():
                break
                
            if os.path.exists(LOG_FILE):
                current_size = os.path.getsize(LOG_FILE)
                if current_size > last_size:
                    with open(LOG_FILE, "r", encoding="utf-8") as f:
                        f.seek(last_size)
                        new_data = f.read()
                        
                    last_size = current_size
                    
                    # Split into lines and parse valid JSON
                    for line in new_data.split("\n"):
                        line = line.strip()
                        if line:
                            try:
                                exp = json.loads(line)
                                yield {
                                    "event": "new_experiment",
                                    "data": json.dumps(exp)
                                }
                            except json.JSONDecodeError:
                                pass
                                
            await asyncio.sleep(1.0)
            
    return EventSourceResponse(event_generator())


if __name__ == "__main__":
    print("🚀 Starting AutoResearch Dashboard on http://localhost:8000")
    uvicorn.run("dashboard:app", host="127.0.0.1", port=8000, reload=True)
