# src/utils/llm_models.py

"""
This file contains the list of available LLM models for use in the CSIRO Research Assistant.
To add or remove models, simply modify the model lists below.

Note: Ensure that any models added here are properly supported in your backend implementation.
"""

# Standard cloud-based models
AVAILABLE_LLMS = [
    "OpenAI (API models):",
    "gpt-5.2",
    "gpt-5.2-pro",
    "gpt-5-mini",
    "gpt-5-nano",
    "gpt-4.1",
    "gpt-4.1-mini",
    "gpt-4.1-nano",
    "gpt-4o",
    "gpt-4o-mini",
    "",
    "Anthropic (Claude API models):",
    "claude-opus-4-1-20250805",
    "claude-opus-4-20250514",
    "claude-sonnet-4-20250514",
    "claude-3-7-sonnet-20250219",
    "claude-3-5-haiku-20241022",
    "claude-3-haiku-20240307",
    "",
    "Google (Gemini API models):",
    "gemini-3-pro-preview",
    "gemini-3-flash-preview",
    "gemini-2.5-pro",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "",
    "Local ollama models: (needs server running, for Devs)",
]

# Development or deprecated models
DEV_LLM_MODELS = [
    "Dev models: expensive or old, -do not use:",
    "gpt-4-turbo-preview",
    "gpt-4-turbo",
    "gpt-3.5-turbo",
    "claude-3-opus-20240229",
    "claude-3-sonnet-20240229",
    "gemini-2.0-flash-exp",
    "gemini-1.5-flash",
    "gemini-1.5-pro",
    "gemini-1.0-pro",
]

# Ollama models configuration
OLLAMA_MODELS = {
    # Large language models
    "qwq": {
        "variants": [":32b"],
        "description": "Experimental research model focused on advancing AI reasoning capabilities",
        "context_windows": {
            ":32b": 32768  # 32K context window
        },
        "recommended_settings": {
            "temperature": 0.7,
            "top_k": 10,
            "top_p": 0.9,
            "repeat_penalty": 1.1,
            "num_batch": 512,
            "num_thread": 8
        }
    },
    "llama3.3": {
        "variants": [":70b"],
        "description": "Meta's Llama 3.3 open source LLM",
        "context_windows": {
            ":70b": 131072  # Updated to match exact spec
        },
        "recommended_settings": {
            "temperature": 0.7,
            "top_k": 10,
            "top_p": 0.9,
            "repeat_penalty": 1.1,
            "num_batch": 512,
            "num_thread": 8
        }
    },
    "llama3.2": {
        "variants": [":1b", ":3b"],
        "description": "Meta's Llama 3.2 small open source LLM"
    },
    "llama3.1": {
        "variants": [":8b", ":70b"],
        "description": "Meta's Llama 3.1 open source LLM"
    },
    "mixtral": {
        "variants": ["", ":8x7b", ":8x22b"],
        "description": "Mixtral's mixture of experts model"
    },
    "mistral": {
        "variants": [""],
        "description": "Mistral AI's 7b efficient model"
    },
    "qwen2.5-Coder-32B-Instruct-abliterated-GGUF": {
        "variants": [""],
        "description": "Qwen2.5-Coder-32B-Instruct-abliterated-GGUF"
    },
    "nemotron-mini": {

        "variants": [""],
        "description": "Nvidia small LM optimized for roleplay, RAG, QA and function calling"
    },
    "granite3-dense": {
        "variants": [":2b",":8b"],
        "description": "IBM granite tool based and RAG"
    },
    "gemma2": {
        "variants": [":2b",":9b",":27b"],
        "description": "Googles Gemma 2"
    },
    "granite3-moe": {
        "variants": [":1b",":3b"],
        "description": "IBM granite Mixture of Experts low latency"
    },
    # Specialized models
    "codellama": {
        "variants": [""],
        "description": "Specialized for code generation"
    },
    "qwen2": {
        "variants": [":1.5b",":7b",":72b"],
        "description": "Alibaba's multilingual model"
    },
    "phi": {
        "variants": [""],
        "description": "Microsoft's compact model"
    }
}

def get_ollama_models():
    """
    Generates the list of all available Ollama models with their variants.
    """
    models = []
    for base_model, config in OLLAMA_MODELS.items():
        for variant in config["variants"]:
            model_name = f"ollama/{base_model}{variant}"
            models.append(model_name)
    return sorted(models)

def get_available_llms():
    """
    Returns the complete list of available LLM models, including Ollama models.
    """
    return AVAILABLE_LLMS + get_ollama_models()

def get_model_description(model_name: str) -> str:
    """
    Returns the description for a given model name.
    Particularly useful for Ollama models.
    """
    if model_name.startswith("ollama/"):
        base_model = model_name.replace("ollama/", "").split(":")[0]
        if base_model in OLLAMA_MODELS:
            return OLLAMA_MODELS[base_model]["description"]
    return ""

def is_ollama_model(model_name: str) -> bool:
    """
    Checks if a given model name is an Ollama model.
    """
    return model_name.startswith("ollama/")

def get_llm_from_identifier(identifier: str, temperature: float = 0.7):
    """Convert a string LLM identifier to an actual LLM instance."""
    from langchain_openai import ChatOpenAI
    from langchain_community.llms import Ollama
    
    try:
        if identifier.startswith('ollama/'):
            model_name = identifier.replace('ollama/', '')
            
            # Define model-specific configurations
            model_configs = {
                "llama3.3:70b": {
                    "num_ctx": 131072,        # Match exact model spec
                    "num_batch": 512,         # Match model output
                    "num_gpu": 1,             # Use GPU
                    "temperature": temperature,
                    "top_k": 10,
                    "top_p": 0.9,
                    "repeat_penalty": 1.1,
                    "num_thread": 8           # Optimize threading
                },
                "default": {
                    "num_ctx": 8192,          # Match embedding length
                    "temperature": temperature
                }
            }
            
            # Get the appropriate config, defaulting to basic config if not specified
            config = model_configs.get(model_name, model_configs["default"])
            
            return Ollama(
                model=model_name,
                **config
            )
        else:
            # For OpenAI and compatible models
            return ChatOpenAI(
                model=identifier,
                temperature=temperature,
                max_tokens=None  # Let the model use its maximum context
            )
    except Exception as e:
        raise Exception(f"Failed to initialize LLM with identifier '{identifier}': {str(e)}")

