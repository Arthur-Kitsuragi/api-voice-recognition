from source.source import WhisperAudioTranscriber, PyannoteDiarizer, SpeakerAligner
from fastapi.responses import FileResponse, JSONResponse
from fastapi import FastAPI, File, UploadFile, HTTPException, Request, Depends
from typing import List, Tuple
from pydantic import BaseModel
import shutil
import tempfile
import torchaudio
import os
import subprocess
from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor
import threading
import asyncio
from config.config import Settings

@asynccontextmanager
async def lifespan(app: FastAPI):

    app.state.settings = Settings()

    executor = ThreadPoolExecutor(max_workers=1)

    model = WhisperAudioTranscriber()

    model1 = PyannoteDiarizer(app.state.settings.api_key)

    model2 = SpeakerAligner()

    model_lock = threading.Lock()

    model1_lock = threading.Lock()

    app.state.executor = executor

    app.state.model_lock = model_lock

    app.state.model1_lock = model1_lock

    app.state.model = model

    app.state.model1 = model1

    app.state.model2 = model2

    yield

    executor.shutdown()

class PredictionResponse(BaseModel):
    """
    Response model for audio processing prediction.

    Attributes:
        status (str): Status of the processing (e.g., "ok").
        dialog (List[Tuple[str, float, float, str]]): 
            List of tuples with speaker info and transcription.
            Each tuple contains:
                - speaker label (str)
                - segment start time (float)
                - segment end time (float)
                - transcribed text (str)
    """
    status: str
    dialog: List[Tuple[str, float, float, str]]

app = FastAPI(lifespan=lifespan)

def prepare_audio(file: UploadFile)-> Tuple[str, str]:
    """
    Prepare uploaded audio file for processing.
    Saves it temporarily and converts to 16kHz mono WAV for models.

    Args:
        file (UploadFile): Uploaded audio file (.mp3 or .wav).

    Returns:
        Tuple[str, str]: Tuple containing paths to:
            - original temporary file
            - processed 16kHz mono WAV file

    Raises:
        HTTPException: If file format is unsupported, cannot be read,
                       or exceeds maximum duration (5 minutes).
    """

    if not (file.filename.lower().endswith(".mp3") or file.filename.lower().endswith(".wav")): raise HTTPException(
        status_code=400,
        detail="Only mp3/wav files are allowed")

    suffix = ".mp3" if file.filename.lower().endswith(".mp3") else ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        waveform, sample_rate = torchaudio.load(tmp_path)
        duration_sec = waveform.shape[1] / sample_rate

    except Exception as e:
        os.remove(tmp_path)
        raise HTTPException(status_code=400, detail=f"Cannot read audio file: {e}")

    if duration_sec > 300:
        os.remove(tmp_path)
        raise HTTPException(status_code=400, detail="Audio is too long (max 5 min)")

    output_path = os.path.join(tempfile.gettempdir(), next(tempfile._get_candidate_names()) + ".wav")

    subprocess.run(
        [
            "ffmpeg",
            "-y",                 
            "-i", tmp_path,
            "-ar", "16000",       
            "-ac", "1",           
            output_path
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )

    return tmp_path, output_path
    
def model_call(tmp_path, audio_path) -> List[Tuple[str, float, float, str]]:
    """
    Run transcription, diarization, and speaker alignment for a single audio file.

    Args:
        tmp_path (str): Path to original temporary uploaded file.
        audio_path (str): Path to processed 16kHz mono WAV file.

    Returns:
        List[Tuple[str, float, float, str]]: Speaker-aligned transcription results.

    Notes:
        Removes temporary files after processing.
    """

    with app.state.model_lock:

        transcription, timestamps = app.state.model.transcribe(tmp_path)

    with app.state.model1_lock:
        
        diarization = app.state.model1.diarize(audio_path)

    os.remove(tmp_path)

    os.remove(audio_path)

    return(app.state.model2.align(transcription, timestamps, diarization))

async def speech_rec(file : UploadFile)-> List[Tuple[str, float, float, str]]:
    """
    Asynchronous wrapper to process uploaded audio file in a background thread.

    Args:
        file (UploadFile): Uploaded audio file.

    Returns:
        List[Tuple[str, float, float, str]]: Speaker-aligned transcription.
    """
    tmp_path, output_path = prepare_audio(file)
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(app.state.executor, lambda: model_call(tmp_path, output_path))


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    """
    Global HTTPException error handler.

    Args:
    request (Request): Request object.
    exc (HTTPException): FastAPI exception.

    Returns:
    JSONResponse: JSON with error description.
    """
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "success": False,
            "error": exc.detail,
            "url": str(request.url)
        }
    )

@app.post("/uploadfiles")
async def create_upload_files(files: List[UploadFile]) -> List[PredictionResponse]:
    """
    Endpoint to upload multiple audio files and get speaker-aligned transcriptions.

    Args:
        files (List[UploadFile]): List of uploaded audio files.

    Returns:
        List[PredictionResponse]: List of responses with transcription per file.
    """
    tasks = [speech_rec(file) for file in files]
    results = await asyncio.gather(*tasks)
    response_list = []
    for res in results:
        response_list.append(PredictionResponse(status="ok", dialog = res))
    return response_list