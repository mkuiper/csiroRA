# app/components/audio_helper.py
import subprocess
import time
import os
import speech_recognition as sr
import threading
import shutil
from typing import List, Optional
import tempfile
import wave

def _detect_audio_backend() -> Optional[str]:
    if shutil.which("parecord") is not None:
        return "pulseaudio"
    if shutil.which("pw-record") is not None:
        return "pipewire"
    if shutil.which("arecord") is not None:
        return "alsa"
    return None

def is_audio_available():
    return _detect_audio_backend() is not None

def check_microphones() -> List[str]:
    backend = _detect_audio_backend()
    if backend is None:
        return ["Audio tools not available"]
    if backend == "pulseaudio" and shutil.which("pactl") is None:
        return ["Audio tools not available"]
    try:
        if backend == "pulseaudio":
            result = subprocess.run(['pactl', 'list', 'sources'], capture_output=True, text=True)
            sources = result.stdout.split('Source #')
            mics = []
            for source in sources[1:]:  # Skip the first empty split
                if 'Name:' in source:
                    name = source.split('Name:')[1].split('\n')[0].strip()
                    if name.endswith(".monitor") or "auto_null" in name:
                        continue
                    mics.append(name)
            if "default" not in mics:
                mics.insert(0, "default")
            return mics or ["default"]
        if backend == "alsa":
            result = subprocess.run(['arecord', '-l'], capture_output=True, text=True)
            mics = []
            for line in result.stdout.splitlines():
                line = line.strip()
                if line.startswith("card "):
                    # Example: card 0: PCH [HDA Intel PCH], device 0: ALC295 Analog [ALC295 Analog]
                    parts = line.split(", device ")
                    if len(parts) == 2:
                        card_part = parts[0].split("card ")[1].split(":")[0].strip()
                        device_part = parts[1].split(":")[0].strip()
                        mics.append(f"hw:{card_part},{device_part}")
            return mics or ["default"]
        if backend == "pipewire":
            return ["default"]
        return ["default"]
    except Exception as e:
        return [f"Error listing microphones: {str(e)}"]

class AudioRecorder:
    def __init__(
        self,
        source="default",
        transcribe_model: Optional[str] = None,
        chunk_seconds: Optional[int] = None,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
    ):
        if source in (None, "", "Audio tools not available"):
            source = "default"
        self.source = source
        self.device_name = source
        self.is_recording = False
        self.process = None
        self.filepath = None
        self.last_error = None
        self.transcribe_model = transcribe_model
        self.chunk_seconds = chunk_seconds
        self.transcribe_language = language
        self.transcribe_prompt = prompt

    def start_recording(self):
        backend = _detect_audio_backend()
        if backend is None:
            self.last_error = "Audio recording is not available in this environment."
            return False
        
        audio_dir = os.path.join(os.getcwd(), "audio_recordings")
        os.makedirs(audio_dir, exist_ok=True)
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        filename = f"recording_{timestamp}.wav"
        self.filepath = os.path.join(audio_dir, filename)

        if backend == "pulseaudio":
            command = ['parecord', '--device', self.source, '--channels=1', '--format=s16le', '--rate=16000', self.filepath]
        elif backend == "pipewire":
            command = ['pw-record', '--format', 's16le', '--rate', '16000', '--channels', '1', self.filepath]
        else:
            device = self.source or "default"
            command = ['arecord', '-D', device, '-f', 'S16_LE', '-r', '16000', '-c', '1', self.filepath]

        try:
            self.process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            time.sleep(0.2)
            if self.process.poll() is not None:
                _, stderr = self.process.communicate()
                self.last_error = stderr.decode().strip() or "Recorder exited immediately."
                self.is_recording = False
                return False
            self.is_recording = True
            self.last_error = None
            return True
        except Exception as e:
            self.last_error = str(e)
            self.is_recording = False
            return False

    def stop_recording(self):
        try:
            audio_file = self._stop_and_save()
            transcription = transcribe_audio(
                audio_file,
                model=self.transcribe_model,
                chunk_seconds=self.chunk_seconds,
                language=self.transcribe_language,
                prompt=self.transcribe_prompt,
            )
            # Delete the audio file after transcription
            if os.path.exists(audio_file):
                os.remove(audio_file)
            return transcription
        except Exception as e:
            print(f"Error in stop_recording: {e}")
            return None

    def _stop_and_save(self):
        if self.is_recording and self.process:
            self.process.terminate()
            self.process.wait()
            self.is_recording = False
            return self.filepath
        return None

def transcribe_audio(
    audio_file_path,
    model: Optional[str] = None,
    chunk_seconds: Optional[int] = None,
    language: Optional[str] = None,
    prompt: Optional[str] = None,
):
    if not os.path.exists(audio_file_path):
        return "Audio file not found"
    
    recognizer = sr.Recognizer()
    try:
        openai_key = os.getenv("OPENAI_API_KEY")
        if openai_key:
            from openai import OpenAI

            model = model or os.getenv("OPENAI_TRANSCRIBE_MODEL", "gpt-4o-transcribe")
            language = language or os.getenv("OPENAI_TRANSCRIBE_LANGUAGE")
            prompt = prompt or os.getenv("OPENAI_TRANSCRIBE_PROMPT")
            if chunk_seconds is None:
                chunk_seconds = int(os.getenv("OPENAI_TRANSCRIBE_CHUNK_SECONDS", "600"))

            def _transcribe_openai(path: str) -> str:
                client = OpenAI(api_key=openai_key)
                with open(path, "rb") as audio_file:
                    kwargs = {"model": model, "file": audio_file}
                    if language:
                        kwargs["language"] = language
                    if prompt:
                        kwargs["prompt"] = prompt
                    response = client.audio.transcriptions.create(**kwargs)
                return getattr(response, "text", "") or ""

            def _split_wav(path: str, max_seconds: int) -> List[str]:
                if max_seconds <= 0:
                    return [path]
                paths = []
                with wave.open(path, "rb") as wf:
                    framerate = wf.getframerate()
                    nchannels = wf.getnchannels()
                    sampwidth = wf.getsampwidth()
                    frames_per_chunk = int(framerate * max_seconds)
                    total_frames = wf.getnframes()
                    if total_frames <= frames_per_chunk:
                        return [path]
                    while True:
                        frames = wf.readframes(frames_per_chunk)
                        if not frames:
                            break
                        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
                        tmp.close()
                        with wave.open(tmp.name, "wb") as out:
                            out.setnchannels(nchannels)
                            out.setsampwidth(sampwidth)
                            out.setframerate(framerate)
                            out.writeframes(frames)
                        paths.append(tmp.name)
                return paths

            chunk_paths = _split_wav(audio_file_path, chunk_seconds) if audio_file_path.lower().endswith(".wav") else [audio_file_path]
            try:
                parts = [_transcribe_openai(p) for p in chunk_paths]
                text = " ".join([p for p in parts if p])
                if text:
                    return text
                return "Transcription returned empty result"
            finally:
                for p in chunk_paths:
                    if p != audio_file_path and os.path.exists(p):
                        os.remove(p)

        with sr.AudioFile(audio_file_path) as source:
            audio_data = recognizer.record(source)
        text = recognizer.recognize_google(audio_data)
        return text
    except sr.UnknownValueError:
        return "Speech recognition could not understand the audio"
    except sr.RequestError as e:
        return f"Could not request results from Google Speech Recognition service; {str(e)}"
    except Exception as e:
        return f"Error during transcription: {str(e)}"

def text_input_fallback():
    """Fallback method for environments where audio recording is not available."""
    return input("Audio recording not available. Please type your input: ")
