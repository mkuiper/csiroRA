import streamlit as st
import asyncio
import websockets
import json

st.title("Real-Time Voice Interaction with OpenAI.  (coming soon)")

if 'websocket' not in st.session_state:
    st.session_state.websocket = None

async def connect_websocket():
    uri = "ws://localhost:3000"
    async with websockets.connect(uri) as websocket:
        st.session_state.websocket = websocket
        while True:
            try:
                message = await websocket.recv()
                data = json.loads(message)
                if data['type'] == 'transcription':
                    st.write(f"Transcription: {data['text']}")
                elif data['type'] == 'response':
                    st.write(f"AI Response: {data['text']}")
            except websockets.exceptions.ConnectionClosed:
                break

if st.button("Start Voice Interaction"):
    asyncio.run(connect_websocket())

st.components.v1.html("""
<script>
    let mediaRecorder;
    let audioChunks = [];

    async function startRecording() {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        mediaRecorder = new MediaRecorder(stream);
        mediaRecorder.ondataavailable = (event) => {
            audioChunks.push(event.data);
            if (mediaRecorder.state === "inactive") {
                const blob = new Blob(audioChunks, { type: 'audio/wav' });
                sendAudioToServer(blob);
            }
        };
        mediaRecorder.start();
    }

    function stopRecording() {
        mediaRecorder.stop();
    }

    function sendAudioToServer(blob) {
        const reader = new FileReader();
        reader.onload = function() {
            const base64data = reader.result.split(',')[1];
            fetch('http://localhost:3000/audio', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({ audio: base64data }),
            });
        };
        reader.readAsDataURL(blob);
    }
</script>
<button onclick="startRecording()">Start Recording</button>
<button onclick="stopRecording()">Stop Recording</button>
""", height=100)
