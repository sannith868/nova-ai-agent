
import time
import torch

from pathlib import Path
from TTS.api import TTS

BASE_DIR = Path(__file__).parent.resolve()

VOICE_FILE = BASE_DIR / "voice" / "my_voice.wav"

OUTPUT_FILE = BASE_DIR / "voice" / "cloned_voice.wav"

MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"


def main():

    print("=" * 50)
    print("NOVA AI - LOCAL VOICE CLONING")
    print("=" * 50)

    if not VOICE_FILE.exists():
        print("Voice recording not found.")
        print(VOICE_FILE)
        return

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)

    print("Device: CPU")
    print("Loading XTTS model...")

    start = time.time()

    tts = TTS(model_name=MODEL_NAME).to("cpu")

    print("Model loaded successfully.")
    print("Generating your cloned voice...")

    text = (
        "Hello Sannith. "
        "I am NOVA, your personalized "
        "artificial intelligence assistant. "
        "I am now speaking using your own voice. "
        "Welcome to NOVA AI."
    )

    tts.tts_to_file(
    text=text,
    speaker_wav=str(VOICE_FILE),
    language="en",
    file_path=str(OUTPUT_FILE),
    speed=1.20
    )

    elapsed = time.time() - start

    print("=" * 50)
    print("Voice cloning successful!")
    print(f"Audio saved: {OUTPUT_FILE}")
    print(f"Time taken: {elapsed:.2f} seconds")
    print("=" * 50)


if __name__ == "__main__":
    main()
