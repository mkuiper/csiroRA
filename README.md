# CSIRO Research Assistant

## Overview

The CSIRO Research Assistant is an AI-powered tool designed to assist researchers in conducting literature reviews, analyzing data, and generating reports. It leverages the crewAI framework for task automation and a Streamlit interface for user interaction.

## Project Structure

```
csiro_research_assistant_v2/
│
├── src/                 # Core implementation
│   ├── crews/          # CrewAI crew implementations
│   │   ├── disease_mechanism_investigation.py
│   │   ├── gene_association_analysis.py
│   │   ├── patent_compound_analysis.py
│   │   ├── topic_overview.py
│   │   └── tools/      # Crew-specific tools
│   │       └── uniprot_tool.py
│   │
│   └── utils/          # Helper functions and utilities
│       ├── crew_factory.py     # Crew creation and management
│       ├── llm_models.py       # LLM model definitions
│       └── ollama_helper.py    # Ollama configuration
│
├── app/                 # Streamlit application
│   ├── Home.py         # Main app entry point
│   ├── components/     # Reusable components
│   │   ├── audio_helper.py
│   │   └── quarto_helper.py
│   ├── pages/          # Streamlit pages
│   │   ├── ai_research_crews.py
│   │   ├── file_manager.py
│   │   └── output_viewer.py
│   └── static/         # Static assets
│       └── images/     # Image resources
│
├── config/             # Configuration files
├── tests/              # Unit and integration tests
├── requirements.txt    # Project dependencies
└── README.md          # Project documentation
```

## Getting Started

1. Clone the repository:
   ```bash
   git clone https://github.com/your-repo/csiro_research_assistant_v2.git
   cd csiro_research_assistant_v2
   ```

2. Create and activate a conda environment:
   ```bash
   conda create -n crew2 python=3.11
   conda activate crew2
   ```

3. Install system dependencies (Ubuntu/Debian):
   ```bash
   sudo apt update
   # Audio stack (choose one): PulseAudio or PipeWire, plus ALSA tools
   sudo apt install pulseaudio-utils alsa-utils portaudio19-dev
   # OR, for PipeWire-based systems:
   # sudo apt install pipewire-audio pipewire-pulse alsa-utils portaudio19-dev
   ```

4. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```

5. Set up environment variables:
   ```bash
   # Create .env file
   cat << EOF > .env
   OPENAI_API_KEY=your_key
   ANTHROPIC_API_KEY=your_key
   GOOGLE_API_KEY=your_key
   SERPER_API_KEY=your_key
   OLLAMA_API_BASE=http://localhost:11434
   # Optional: audio transcription settings (OpenAI Whisper)
   OPENAI_TRANSCRIBE_MODEL=gpt-4o-transcribe
   # Alternatives:
   # OPENAI_TRANSCRIBE_MODEL=gpt-4o-mini-transcribe
   # OPENAI_TRANSCRIBE_MODEL=gpt-4o-transcribe-diarize
   OPENAI_TRANSCRIBE_LANGUAGE=en
   # Chunking longer recordings (seconds per chunk)
   OPENAI_TRANSCRIBE_CHUNK_SECONDS=600
   EOF
   ```

6. Run the Streamlit app:
   ```bash
   streamlit run app/Home.py
   ```

## Language Model Configuration

The CSIRO Research Assistant supports multiple language models through LiteLLM integration. Model configurations are managed in `src/utils/llm_models.py`.

### Available Model Types

1. **Cloud-based Models**
   - OpenAI (GPT-4, GPT-3.5)
   - Anthropic (Claude-3 variants)
   - Google (Gemini Pro variants)

2. **Local Models (Ollama)**
   - Various open-source models (Llama, Mixtral, etc.)
   - Requires Ollama server running locally

### Managing LLM Models

Models are defined in `src/utils/llm_models.py` in several categories:

```python
# Standard production models
AVAILABLE_LLMS = [
    "gpt-4o",
    "claude-3-opus-20240229",
    ...
]

# Development or deprecated models
DEV_LLM_MODELS = [
    "Dev models: expensive or old, -do not use:",
    "o1-mini",
    ...
]

# Ollama model configurations
OLLAMA_MODELS = {
    "llama2": {
        "variants": ["", ":13b", ":70b"],
        "description": "Meta's open source LLM"
    },
    ...
}
```

To add or modify models:

1. **Adding Cloud Models**
   - Add model names to `AVAILABLE_LLMS` list
   - Ensure API keys are configured in `.env`

2. **Adding Ollama Models**
   ```python
   OLLAMA_MODELS["new_model"] = {
       "variants": ["", ":variant1"],
       "description": "Description of the model"
   }
   ```

3. **Removing Models**
   - Remove from appropriate list or dictionary
   - Consider moving to `DEV_LLM_MODELS` if deprecating

### Using Local Models (Ollama)

1. Install Ollama:
   ```bash
   # Linux/macOS
   curl https://ollama.ai/install.sh | sh
   ```

2. Start Ollama server:
   ```bash
   ollama serve
   ```

3. Pull desired models:
   ```bash
   ollama pull llama2
   ollama pull mixtral
   ```

4. Configure Ollama in the application:
   - Default URL: http://localhost:11434
   - Can be modified in Settings page

## Memory Management

[Previous memory management section remains the same]

## Development

- Add new agents in `src/agents/`
- Define tasks in `src/tasks/`
- Compose crews in `src/crews/`
- Create custom tools in `src/tools/`
- Define output schemas in `src/models/`
- Add Streamlit pages in `app/pages/`

### Adding New Crews

1. Add a new crew to `src/crews/`
2. Run the update script:
   ```bash
   python src/utils/update_crew_info.py
   ```

## Testing

Run the tests using pytest:

```bash
pytest tests/
```

## Environment Variables

Create a `.env` file with your API keys:
```
OPENAI_API_KEY=your_key
ANTHROPIC_API_KEY=your_key
GOOGLE_API_KEY=your_key
OLLAMA_API_BASE=http://localhost:11434
```

## Contributing

Please read CONTRIBUTING.md for details on our code of conduct and the process for submitting pull requests.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Troubleshooting

### Common Issues

1. **Ollama Connection Issues**
   - Ensure Ollama server is running (`ollama serve`)
   - Check URL configuration (default: http://localhost:11434)
   - Verify model is installed (`ollama list`)

2. **Model Availability**
   - Check API keys in `.env` for cloud models
   - Ensure required models are pulled for Ollama
   - Verify model names in `llm_models.py`

3. **Memory Issues**
   - Use memory reset feature if experiencing inconsistencies
   - Check available disk space for local models
   - Monitor RAM usage with large models
