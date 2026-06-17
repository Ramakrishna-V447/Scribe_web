import os
import shutil
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from backend.ml_pipeline import process_audio_file

app = FastAPI(title="Medical Audio Transcription API")

# Allow CORS for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Create a temporary directory for uploaded files if it doesn't exist
TEMP_DIR = "temp_uploads"
os.makedirs(TEMP_DIR, exist_ok=True)

@app.post("/api/transcribe")
async def transcribe_audio_endpoint(file: UploadFile = File(...)):
    """
    Endpoint to receive an audio file, process it, and return the transcript.
    """
    if not file.filename:
        return JSONResponse(status_code=400, content={"error": "No file uploaded"})

    file_path = os.path.join(TEMP_DIR, file.filename)
    
    try:
        # Save the uploaded file temporarily
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        print(f"File saved to {file_path}. Starting processing...")
        
        # Run the ML pipeline
        result = process_audio_file(file_path)
        
        # Clean up the temporary file
        if os.path.exists(file_path):
            os.remove(file_path)
            
        if not result.get("success"):
            return JSONResponse(status_code=500, content={"error": result.get("error", "Unknown error occurred")})
            
        return result
        
    except Exception as e:
        if os.path.exists(file_path):
            os.remove(file_path)
        return JSONResponse(status_code=500, content={"error": str(e)})

# Mount the frontend directory to serve the website
# This ensures that going to http://localhost:8000/ serves the frontend
app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
