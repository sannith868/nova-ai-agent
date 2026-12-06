
import time
import uuid
import torch
import threading

from pathlib import Path
from TTS.api import TTS
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field


BASE_DIR = Path(__file__).parent.resolve()

VOICE_FILE = BASE_DIR / "voice" / "my_voice.wav"

OUTPUT_DIR = BASE_DIR / "media"
OUTPUT_DIR.mkdir(exist_ok=True)

MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"

torch.set_num_threads(2)
torch.set_num_interop_threads(1)

app = FastAPI(
    title="NOVA Local Voice Server",
    version="1.0"
)

tts_model = None
model_lock = threading.Lock()


class VoiceRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1500)
    speed: float = Field(default=1.20, ge=0.8, le=1.5)


def get_model():
    global tts_model

    if tts_model is None:
        print("Loading XTTS voice model...")

        tts_model = TTS(
            model_name=MODEL_NAME
        ).to("cpu")

        print("XTTS model loaded successfully.")

    return tts_model


@app.get("/")
def home():
    return {
        "service": "NOVA Local Voice Server",
        "status": "running",
        "device": "CPU",
        "model_loaded": tts_model is not None,
        "voice_available": VOICE_FILE.exists()
    }


@app.post("/speak")
def generate_voice(request: VoiceRequest):

    text = request.text.strip()

    if not text:
        raise HTTPException(
            status_code=400,
            detail="Text cannot be empty."
        )

    if not VOICE_FILE.exists():
        raise HTTPException(
            status_code=404,
            detail="Voice recording not found."
        )

    filename = f"cloned_{uuid.uuid4().hex}.wav"
    output_path = OUTPUT_DIR / filename

    start = time.time()

    try:
        with model_lock:

            model = get_model()

            print("Generating cloned speech...")

            model.tts_to_file(
                text=text,
                speaker_wav=str(VOICE_FILE),
                language="en",
                file_path=str(output_path),
                speed=request.speed
            )

        elapsed = round(time.time() - start, 2)

        print(f"Voice generated in {elapsed} seconds")

        return FileResponse(
            path=str(output_path),
            media_type="audio/wav",
            filename=filename,
            headers={
                "X-Generation-Time": str(elapsed)
            }
        )

    except Exception as error:

        output_path.unlink(missing_ok=True)

        print("Voice generation error:", error)

        raise HTTPException(
            status_code=500,
            detail="Local voice generation failed."
        )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8001
    )
