import streamlit as st
import websocket
import json
import os
import base64
import pyaudio
import wave
import tempfile
from src.utils.crew_factory import get_crew_classes
from dotenv import load_dotenv
from app.components.audio_helper import is_audio_available

# Load environment variables
load_dotenv()

def realtime_voice_interaction(welcome_message):
    if not is_audio_available():
        st.warning("Advanced voice mode is not available in this environment. Falling back to text input.")
        # Implement a text-based fallback here
        return text_based_interaction(welcome_message)
    
    try:
        # Your existing realtime voice interaction code here
        pass
    except Exception as e:
        st.error(f"An error occurred during voice interaction: {str(e)}")
        if st.session_state.get('debug_mode', False):
            st.exception(e)
        return None, None, None

def text_based_interaction(welcome_message):
    # Implement a text-based version of your interaction here
    pass

def Xrealtime_voice_interaction(initial_message=None):
    """
    Conducts an interactive voice session with the user to refine research topics and select AI crews.
    
    Args:
    initial_message (str, optional): An initial message to start the conversation with the AI.

    Returns:
    tuple: (topic, keywords, selected_crew) extracted from the conversation.
    """
    st.write("Starting advanced voice interaction...")
    
    # WebSocket connection setup
    ws = websocket.WebSocket()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        st.error("OpenAI API key not found. Please check your .env file.")
        return None, None, None

    try:
        ws.connect("wss://api.openai.com/v1/realtime?model=gpt-4o-realtime-preview-2024-10-01", 
                   header={"Authorization": f"Bearer {api_key}",
                           "OpenAI-Beta": "realtime=v1"})
    except Exception as e:
        st.error(f"Failed to connect to OpenAI API: {str(e)}")
        return None, None, None

    # Get available crews for the AI to recommend
    crews = get_crew_classes()
    crew_names = list(crews.keys())

    # Initial instructions for the AI assistant
    initial_instructions = f"""
    You are an AI research assistant designed to help users refine their research topics and select appropriate AI crews for their projects. Your task is to:
    1. Help the user define a clear and focused research topic.
    2. Suggest relevant keywords for their research.
    3. Recommend the most suitable AI crew from the following options: {', '.join(crew_names)}.
    
    Engage in a conversation with the user, asking clarifying questions if needed. Be concise in your responses.
    After the conversation, provide a summary in the following format:
    Research Topic: [Refined topic]
    Keywords: [comma-separated list of keywords]
    Recommended Crew: [Name of the recommended crew]
    """

    # Send initial instructions and voice settings to the AI
    try:
        ws.send(json.dumps({
            "type": "session.update",
            "session": {
                "instructions": initial_instructions,
                "voice": st.session_state.get('advanced_voice', 'alloy')
            }
        }))

        # Send initial message if provided
        if initial_message:
            ws.send(json.dumps({
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{
                        "type": "text",
                        "text": initial_message
                    }]
                }
            }))
            ws.send(json.dumps({"type": "response.create"}))
            st.write(f"AI Assistant: {initial_message}")

    except Exception as e:
        st.error(f"Error setting up the conversation: {str(e)}")
        return None, None, None

    # Audio recording setup
    CHUNK = 1024
    FORMAT = pyaudio.paInt16
    CHANNELS = 1
    RATE = 24000
    
    p = pyaudio.PyAudio()
    stream = p.open(format=FORMAT,
                    channels=CHANNELS,
                    rate=RATE,
                    input=True,
                    frames_per_buffer=CHUNK)

    frames = []

    st.write("Please speak your research interests...")
    recording = st.empty()
    stop_recording = st.button("Stop Advanced Recording")

    # Record audio until the user stops the recording
    while not stop_recording:
        data = stream.read(CHUNK)
        frames.append(data)
        recording.write("Recording... (Click 'Stop Advanced Recording' when finished)")

    # Clean up audio recording
    stream.stop_stream()
    stream.close()
    p.terminate()

    # Save the recorded audio to a temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_audio:
        wf = wave.open(temp_audio.name, 'wb')
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(p.get_sample_size(FORMAT))
        wf.setframerate(RATE)
        wf.writeframes(b''.join(frames))
        wf.close()

    # Send the audio to the Realtime API
    try:
        with open(temp_audio.name, "rb") as audio_file:
            audio_base64 = base64.b64encode(audio_file.read()).decode('utf-8')

        ws.send(json.dumps({
            "type": "conversation.item.create",
            "item": {
                "type": "message",
                "role": "user",
                "content": [{
                    "type": "input_audio",
                    "audio": audio_base64
                }]
            }
        }))

        ws.send(json.dumps({"type": "response.create"}))

    except Exception as e:
        st.error(f"Error sending audio to API: {str(e)}")
        return None, None, None

    # Process the response from the AI
    topic = ""
    keywords = []
    selected_crew = ""
    full_conversation = ""

    try:
        while True:
            response = json.loads(ws.recv())
            if response["type"] == "response.content_part.added":
                content = response["content_part"]["content"]
                if content["type"] == "text":
                    text = content["text"]
                    st.write(f"AI Assistant: {text}")
                    full_conversation += text + "\n"
            elif response["type"] == "response.done":
                break

    except Exception as e:
        st.error(f"Error processing AI response: {str(e)}")
    finally:
        ws.close()

    # Extract topic, keywords, and selected crew from the full conversation
    lines = full_conversation.split('\n')
    for line in lines:
        if line.startswith("Research Topic:"):
            topic = line.split("Research Topic:")[1].strip()
        elif line.startswith("Keywords:"):
            keywords = [kw.strip() for kw in line.split("Keywords:")[1].split(",")]
        elif line.startswith("Recommended Crew:"):
            selected_crew = line.split("Recommended Crew:")[1].strip()

    if topic and keywords and selected_crew:
        st.write(f"Extracted Topic: {topic}")
        st.write(f"Extracted Keywords: {', '.join(keywords)}")
        st.write(f"Selected Crew: {selected_crew}")
        return topic, keywords, selected_crew
    else:
        st.error("Failed to extract complete information from the conversation.")
        return None, None, None

if __name__ == "__main__":
    welcome_message = "Welcome to the advanced voice interaction. I'm here to help you refine your research topic and select the most suitable AI crew. Please describe your research interests when you're ready."
    realtime_voice_interaction(welcome_message)
