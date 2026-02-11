import os
import sys
from pathlib import Path
import base64
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
import requests
from app.components.audio_helper import check_microphones, AudioRecorder, transcribe_audio, is_audio_available
from app.components.quarto_helper import display_quarto_output
from src.utils.crew_factory import get_crew_names, get_crew_description, create_and_run_crew
from src.utils.llm_models import get_available_llms
from src.utils.ollama_helper import OllamaConfig
OllamaConfig.setup_environment()

import json
from datetime import datetime
from time import time
from datetime import timedelta

# Add the project root to the Python path
project_root = Path(__file__).resolve().parents[2]
sys.path.append(str(project_root))

def img_to_base64(img_path):
    with open(img_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode()

# Get the path to the images
current_dir = Path(__file__).resolve().parent
app_dir = current_dir.parent
background_path = app_dir / "static" / "images" / "ai_research_background.jpg"
logo_path = app_dir / "static" / "images" / "csiro_logo.png"

# Convert images to base64
background_image = img_to_base64(background_path)
logo_base64 = img_to_base64(logo_path)

class CrewAIEncoder(json.JSONEncoder):
    def default(self, obj):
        if hasattr(obj, '__dict__'):
            return obj.__dict__
        return super().default(obj)

def save_crew_output(output, output_dir):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"crew_output_{timestamp}.json"
    filepath = Path(output_dir) / filename
    
    with open(filepath, 'w') as f:
        json.dump(output, f, indent=2, cls=CrewAIEncoder)
    
    return filepath

# Check if debug mode is enabled
debug_mode = st.session_state.get('debug_mode', False)

# Load environment variables
load_dotenv()

# Initialize OpenAI client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Note: This function should be updated if the process for getting available LLMs changes
available_llms = get_available_llms()

def process_input(text, model="gpt-4o-mini"):
    crew_names = get_crew_names()
    
    messages = [
        {"role": "system", "content": "You are an AI research assistant. Given a spoken input, extract the main research topic, suggest relevant keywords, and recommend the most suitable research crew from the available options."},
        {"role": "user", "content": f"Process this input: '{text}'. Provide a succinct research topic, 3-5 keywords as a comma-separated list, and suggest one of these crews based on the request: {', '.join(crew_names)}. Format your response as 'Topic: <topic>\nKeywords: <keywords>\nSuggested Crew: <crew>'."}
    ]
    response = client.chat.completions.create(model=model, messages=messages)
    return response.choices[0].message.content

def process_text_input(text):
    """Process the text input and update the session state with suggestions."""
    with st.spinner("Processing your request..."):
        processed_input = process_input(text)
        
        # Parse the response
        topic, keywords, crew = processed_input.split("\n")
        st.session_state.research_topic = topic.split(": ")[1]
        st.session_state.keywords = keywords.split(": ")[1]
        st.session_state.selected_crew = crew.split(": ")[1]

def show():
    st.title(" ")

    # Remove the duplicate text input fields here - we'll only use them in the main flow

    if background_image:
        st.markdown(
            f"""
            <style>
            .stApp {{
                background-image: linear-gradient(rgba(255, 255, 255, 0.8), rgba(255, 255, 255, 0.7)), url("data:image/jpg;base64,{background_image}");
                background-size: cover;
                background-repeat: no-repeat;
                background-attachment: fixed;
            }}
            .stApp > header {{
                background-color: rgba(255, 255, 255, 0.7);
            }}
            .stApp .block-container {{
                background-color: rgba(255, 255, 255, 0.8);
                padding: 20px;
                border-radius: 10px;
            }}
            .big-font {{
                font-size: 20px !important;
                font-weight: bold;
            }}
            .stButton>button {{
                width: auto !important;
            }}
            button[kind="primary"] {{
                background-color: #00843D !important;
                color: white !important;
                font-size: 24px !important;
                padding: 20px 40px !important;
                width: 100% !important;
                border-radius: 10px !important;
                margin: 20px 0 !important;
            }}
            .sidebar .stButton>button {{
                background-color: #666666 !important;
                color: white !important;
                padding: 8px 16px !important;
                border-radius: 5px !important;
            }}
            .guidelines-title {{
                color: #00843D;
                font-size: 1.1em;
                font-weight: bold;
                margin-top: 15px;
                margin-bottom: 10px;
            }}
            .guidelines-content {{
                margin-left: 20px;
                margin-bottom: 15px;
            }}
            .crew-description {{
                max-height: 150px;
                overflow-y: auto;
            }}
            </style>
            <div style="display: flex; align-items: center; margin-bottom: 1rem;">
                <img src="data:image/png;base64,{logo_base64}" style="width: 80px; margin-right: 1rem;">
                <h1 style="margin: 0;">AI Research Crews</h1>
            </div>
            """,
            unsafe_allow_html=True
        )

    else:
        st.warning("Background image not found. Please check the image file path.")

    # Audio Input Section
    st.markdown('<p class="big-font">Audio Input</p>', unsafe_allow_html=True)
    col1, col2, col3, col4 = st.columns([2, 1, 1, 2])
    
    with col1:
        audio_available = is_audio_available()
        mics = check_microphones()
        selected_mic = st.selectbox("Select Microphone", mics, index=0)
        if not audio_available or (mics and "Audio tools not available" in mics[0]):
            st.info("Audio tools not detected. Install PipeWire/PulseAudio or ALSA utilities to enable recording.")

    with col3:
        model_options = [
            "gpt-4o-transcribe",
            "gpt-4o-mini-transcribe",
            "gpt-4o-transcribe-diarize",
        ]
        selected_model = st.selectbox(
            "Transcription Model",
            model_options,
            index=0,
            help="Choose accuracy vs speed, or diarization for speaker labels.",
        )

    if 'audio_recorder' not in st.session_state or st.session_state.audio_recorder.device_name != selected_mic:
        st.session_state.audio_recorder = AudioRecorder(
            selected_mic,
            transcribe_model=selected_model,
        )
    else:
        st.session_state.audio_recorder.transcribe_model = selected_model

    if 'is_recording' not in st.session_state:
        st.session_state.is_recording = False

    with col2:
        if st.button("Record/Stop", disabled=not audio_available or (mics and "Audio tools not available" in mics[0])):
            st.session_state.is_recording = not st.session_state.is_recording
            if st.session_state.is_recording:
                started = st.session_state.audio_recorder.start_recording()
                if not started:
                    st.session_state.is_recording = False
                    st.warning(st.session_state.audio_recorder.last_error or "Audio recording could not start.")
            else:
                transcription = st.session_state.audio_recorder.stop_recording()
                if transcription:
                    st.session_state.transcription = transcription
                    # Remove audio file reference since we no longer keep it
                    st.session_state.pop('audio_file', None)

    with col4:
        if st.session_state.get('audio_file'):
            st.audio(st.session_state.audio_file)

    with st.expander("Audio settings", expanded=False):
        chunk_seconds = st.slider(
            "Max seconds per transcription chunk",
            min_value=60,
            max_value=1800,
            value=600,
            step=60,
            help="Long recordings are split into chunks for Whisper.",
        )
        st.session_state.audio_recorder.chunk_seconds = chunk_seconds

    # Display recording status
    if st.session_state.is_recording:
        st.warning("Recording in progress...")
    elif st.session_state.get('audio_file'):
        st.success("Recording completed. You can now process the audio.")

    # Transcription display (1 line high)
    if st.session_state.get('transcription'):
        transcription = st.text_input(
            "Transcription", 
            value=st.session_state.transcription, 
            key="transcription_input",
            help="You can edit this text or enter your own research query directly"
        )
        
        # Add a button to process the text input
        col1, col2, col3 = st.columns([2,1,2])
        with col2:
            st.button(
                "Process Text", 
                help="Analyzes your input to suggest:\n��� A focused research topic\n• Relevant keywords\n• The most suitable AI research crew",
                on_click=lambda: process_text_input(transcription) if transcription else None
            )
    else:
        # Allow direct text input even without audio recording
        st.markdown('<p class="big-font">Enter your research query</p>', unsafe_allow_html=True)
        transcription = st.text_input(
            "Enter your research query",
            key="direct_text_input",
            help="Enter your research query directly or use audio recording above",
            label_visibility="collapsed"  # Hide the label since we're showing it with markdown
        )
        
        if transcription:  # Only show process button if there's text
            col1, col2, col3 = st.columns([2,1,2])
            with col2:
                st.button(
                    "Process Text", 
                    help="Analyzes your input to suggest:\n• A focused research topic\n• Relevant keywords\n• The most suitable AI research crew",
                    on_click=lambda: process_text_input(transcription) if transcription else None
                )

    # Research input
    st.markdown('<p class="big-font">Research Topic</p>', unsafe_allow_html=True)
    research_topic = st.text_input("Research Topic", value=st.session_state.get('research_topic', ''), key="research_topic_input", label_visibility="collapsed")
    st.markdown('<p class="big-font">Keywords (comma-separated)</p>', unsafe_allow_html=True)
    keywords = st.text_input("Keywords", value=st.session_state.get('keywords', ''), key="keywords_input", label_visibility="collapsed")

    crew_names = get_crew_names()

    st.markdown('<p class="big-font">Select AI Crew</p>', unsafe_allow_html=True)
    selected_crew = st.selectbox(
        "Select AI Crew", 
        crew_names, 
        index=crew_names.index(st.session_state.get('selected_crew', crew_names[0])) if st.session_state.get('selected_crew') in crew_names else 0,
        key="crew_selection", 
        label_visibility="collapsed"
    )

    # Display crew description
    st.sidebar.markdown("## Crew Description")
    st.sidebar.markdown(f'<div class="crew-description">{get_crew_description(selected_crew)}</div>', unsafe_allow_html=True)

    # LLM Selection
    st.sidebar.markdown("## LLM Selection")
    
    # Debug output for model lists
    if debug_mode:
        st.sidebar.markdown("### Debug: Model Lists")
        st.sidebar.write("Available LLMs:")
        st.sidebar.write(available_llms)
        st.sidebar.write("\nOllama Models:")
        st.sidebar.write(get_ollama_models())
    
    # Agent LLM Selection
    st.sidebar.markdown("### Agent LLM")
    selected_llm = st.sidebar.selectbox(
        "Choose Agent LLM",
        available_llms,
        index=0,
        key="agent_llm_select"
    )
    temperature = st.sidebar.slider(
        "Agent Temperature", 
        min_value=0.0, 
        max_value=1.0, 
        value=0.1, 
        step=0.05,
        key="agent_temperature_slider"
    )

    # crewAI Configuration
    st.sidebar.markdown("## crewAI Config")
    use_memory = st.sidebar.checkbox("Use Memory", value=True, key="memory_checkbox")
    use_planning = st.sidebar.checkbox("Use Planning", value=False, key="planning_checkbox")
    process_type = st.sidebar.selectbox(
        "Process Type", 
        ["Sequential", "Hierarchical"],
        key="process_type_select"
    )
    # Warning for hierarchical mode
    if process_type == "Hierarchical":
        st.sidebar.warning("⚠️ **Note:** Hierarchical mode typically results in higher token usage and costs as it requires additional LLM calls for management and coordination. Consider using Sequential mode for simpler tasks.")


    # Manager LLM Selection (only shown when Hierarchical is selected)
    if process_type == "Hierarchical":
        st.sidebar.markdown("### Manager LLM")
        manager_llm = st.sidebar.selectbox(
            "Choose Manager LLM",
            available_llms,
            index=available_llms.index(selected_llm) if selected_llm in available_llms else 0,
            help="Select the LLM to be used by the manager agent in hierarchical process",
            key="manager_llm_select"
        )
        manager_temperature = st.sidebar.slider(
            "Manager Temperature", 
            min_value=0.0, 
            max_value=1.0, 
            value=0.1, 
            step=0.05,
            help="Temperature setting for the manager LLM",
            key="manager_temperature_slider"
        )

    # Display current working directory
    if 'current_dir' not in st.session_state:
        st.session_state.current_dir = str(Path.home() / "CSIRO_Research_Assistant")

    st.sidebar.markdown("## Output Directory:")
    output_dir = st.sidebar.text_input("Output Directory", value=st.session_state.current_dir)

    # Add button to go to file manager
    if st.sidebar.button("Change Directory"):
        st.switch_page("pages/file_manager.py")





    # When selecting an Ollama model:
    if selected_llm.startswith("ollama/"):
        st.sidebar.markdown("## Ollama Configuration")
       
        # Ollama server configuration
        ollama_host = st.sidebar.text_input(
            "Ollama Host",
            value=os.getenv("OLLAMA_HOST", "localhost"),
            help="Hostname or IP address of the Ollama server"
        )
        
        ollama_port = st.sidebar.text_input(
            "Ollama Port",
            value=os.getenv("OLLAMA_PORT", "11434"),
            help="Port number of the Ollama server"
        )
        
        use_ssl = st.sidebar.checkbox(
            "Use HTTPS",
            value=os.getenv("OLLAMA_USE_SSL", "false").lower() == "true",
            help="Enable if your Ollama server uses HTTPS"
        )
        
        # Construct the base URL
        protocol = "https" if use_ssl else "http"
        ollama_base_url = f"{protocol}://{ollama_host}:{ollama_port}"
        
        # Display the full URL
        st.sidebar.markdown(f"**Full URL**: `{ollama_base_url}`")
        
        # Simple availability check with timeout
        def check_ollama_server(url, timeout=5):
            try:
                response = requests.get(f"{url}/api/version", timeout=timeout)
                if response.status_code == 200:
                    version = response.json().get('version', 'unknown')
                    return True, version
                return False, f"Server returned status {response.status_code}"
            except requests.exceptions.ConnectionError:
                return False, "Could not connect to server"
            except requests.exceptions.Timeout:
                return False, "Connection timed out"
            except Exception as e:
                return False, str(e)
        
        # Check server availability
        if st.sidebar.button("Test Connection"):
            with st.spinner("Testing connection to Ollama server..."):
                is_available, status = check_ollama_server(ollama_base_url)
            if is_available:
                st.sidebar.success(f"✅ Connected successfully! Server version: {status}")
            else:
                st.sidebar.error(f"❌ Connection failed: {status}")
        
        # Update environment if changed
        if ollama_base_url != os.getenv("OLLAMA_API_BASE"):
            os.environ["OLLAMA_API_BASE"] = ollama_base_url
            os.environ["OLLAMA_HOST"] = ollama_host
            os.environ["OLLAMA_PORT"] = ollama_port
            os.environ["OLLAMA_USE_SSL"] = str(use_ssl).lower()
            OllamaConfig.setup_environment()
            st.rerun()
        
        # Add model check and pull option
        selected_model = selected_llm.replace("ollama/", "")
        if st.sidebar.button("Check/Pull Model"):
            try:
                # First check if model exists
                response = requests.get(f"{ollama_base_url}/api/tags")
                if response.status_code == 200:
                    available_models = [model['name'] for model in response.json().get('models', [])]
                    if selected_model in available_models:
                        st.sidebar.success(f"Model {selected_model} is already available")
                    else:
                        st.sidebar.info(f"Pulling model {selected_model}...")
                        try:
                            # For remote servers, we might need to handle pulls differently
                            pull_url = f"{ollama_base_url}/api/pull"
                            response = requests.post(pull_url, json={"name": selected_model})
                            if response.status_code == 200:
                                st.sidebar.success(f"Successfully pulled {selected_model}")
                            else:
                                st.sidebar.error(f"Failed to pull model: {response.text}")
                        except Exception as e:
                            st.sidebar.error(f"Failed to pull model: {str(e)}")
            except requests.RequestException as e:
                st.sidebar.error(f"Failed to check model status: {str(e)}")




    # Launch crew button 
    col1, col2, col3 = st.columns([1,2,1])

#   if st.button("Launch AI Crew", type="primary", use_container_width=True):
    with col2:
        if st.button("Launch AI Crew", type="primary"):
            if not research_topic:
                st.error("Please enter a research topic.")
            else:
                st.success(f"Launching {selected_crew} crew for topic: {research_topic}")

                crew_args = {
                    "crew_type": selected_crew,
                    "topic": research_topic,
                    "keywords": keywords,
                    "use_memory": use_memory,
                    "use_planning": use_planning,
                    "process_type": process_type,
                    "output_dir": output_dir,
                    "selected_llm": selected_llm,
                    "temperature": temperature
                }

                # Add manager LLM configuration if hierarchical process is selected
                if process_type == "Hierarchical":
                    crew_args["manager_llm"] = manager_llm
                    crew_args["manager_temperature"] = manager_temperature

                # Display kwargs if debug mode is enabled
                if debug_mode:
                    st.subheader("Debug: Crew Arguments")
                    st.json(crew_args)

                start_time = time()
                with st.spinner("Crew is working on your request..."):
                    try:
                        result = create_and_run_crew(**crew_args)
                    except Exception as e:
                        st.error(f"An error occurred: {str(e)}")
                        result = None
                end_time = time()
                execution_time = end_time - start_time
                
                # Format execution time
                time_delta = timedelta(seconds=execution_time)
                minutes = time_delta.seconds // 60
                seconds = time_delta.seconds % 60
                execution_time_str = f"{minutes}m {seconds}s"

                # After the crew execution
                if result is not None:
                    if isinstance(result, dict):
                        st.markdown("## Research Results")
                        st.info(f"⏱️ Execution Time: {execution_time_str}")
                        
                        # Add execution time to the result dictionary
                        result["execution_time"] = {
                            "seconds": execution_time,
                            "formatted": execution_time_str
                        }
                        
                        # Save the current values
                        st.session_state['last_research_topic'] = research_topic
                        st.session_state['last_keywords'] = keywords
                        
                        # Save the file and create viewer link
                        saved_file = save_crew_output(result, output_dir)
                        st.success(f"Crew output saved to: {saved_file}")
                        
                        col1, col2, col3 = st.columns([1,2,1])
                        with col2:
                            # Set the session state
                            st.session_state['selected_file'] = str(saved_file)
                            st.session_state['current_dir'] = str(Path(saved_file).parent)
                            
                            # Create a simple link with query parameters
                            file_path = str(saved_file).replace(' ', '%20')
                            st.markdown(
                                f"""
                                <a href="/output_viewer?file={file_path}" target="_self">
                                    <button>View in Output Viewer 📄</button>
                                </a>
                                """,
                                unsafe_allow_html=True
                            )
                        
                        # Display Raw Output
                        if "raw_output" in result:
                            st.markdown("### Raw Output")
                            st.text_area("Raw Output", result["raw_output"], height=300)
                        
                        # Display Token Usage
                        if "token_usage" in result:
                            st.markdown("### Token Usage")
                            if hasattr(result["token_usage"], '__dict__'):
                                token_usage_dict = result["token_usage"].__dict__
                            else:
                                token_usage_dict = result["token_usage"]
                            st.json(token_usage_dict)                    
                        # Display Tasks Output
                        if "tasks_output" in result:
                            st.markdown("### Tasks Output")
                            for i, task in enumerate(result["tasks_output"]):
                                with st.expander(f"Task {i+1}: {task['description']}"):
                                    st.text_area("Output", task['raw'], height=200)
                        
                        # Display Created Files
                        if "created_files" in result:
                            st.markdown("### Created Files")
                            for file in result["created_files"]:
                                file_path = Path(file)
                                if file_path.exists():
                                    with st.expander(f"File: {file_path.name}"):
                                        with open(file_path, 'r') as f:
                                            st.text_area(file_path.name, f.read(), height=400)
                                else:
                                    st.warning(f"File {file} was reported as created but not found in the output directory.")
                        
                        # Display full CrewOutput
                        st.markdown("### Full CrewOutput")
                        st.json(json.dumps(result, cls=CrewAIEncoder))
                        
                    elif isinstance(result, str):
                        st.markdown("## Research Results")
                        st.text_area("Results", result, height=300)
                        
                        # Save string result to a text file
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        filename = f"crew_output_{timestamp}.txt"
                        filepath = Path(output_dir) / filename
                        with open(filepath, 'w') as f:
                            f.write(result)
                        st.success(f"Crew output saved to: {filepath}")
                    
                    else:
                        st.error("An unexpected error occurred. The crew did not return valid results.")


    with st.expander("📋 Help / Usage Guidelines", expanded=False):
        st.markdown("""
        <div>
        1. Set Working Directory:<br>
            • Use 'Change Directory' in sidebar to set where research outputs will be stored<br>
        <br>
        2. Input Your Query:<br>
            Option A - Voice Input:<br>
            • Select microphone and click 'Record/Stop'<br>
            • Your recording will be automatically transcribed<br>
            
            Option B - Text Input:<br>
            • Type your research query directly into the text box<br>
        <br>
        3. Process Query:<br>
            • Click 'Process Text' to analyze your input<br>
            • System will suggest:<br>
                - Focused research topic<br>
                - Relevant keywords<br>
                - Most suitable AI research crew<br>
        <br>
        4. Configure Analysis:<br>
            • Select LLM model and adjust settings in sidebar<br>
            • Choose process type (Sequential recommended)<br>
        <br>
        5. Launch Research:<br>
            • Review suggestions and settings<br>
            • Click 'Launch AI Crew' to begin analysis<br>
            • Results will be saved to your working directory<br>
        </div>
        """, unsafe_allow_html=True)


# Initialize session state
if 'research_topic' not in st.session_state:
    st.session_state.research_topic = ''
if 'keywords' not in st.session_state:
    st.session_state.keywords = ''
if 'selected_crew' not in st.session_state:
    crew_names = get_crew_names()
    st.session_state.selected_crew = crew_names[0] if crew_names else ''

# Call the show function
if __name__ == "__main__":
    show()
    # Footer
    st.markdown("---")
    st.text("© 2024 CSIRO Research Assistant. Background images by David Goodsell.")
