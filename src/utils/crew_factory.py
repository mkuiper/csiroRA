# src/utils/crew_factory.py

import os
import json
import importlib
import streamlit as st
from typing import Dict, Any

CREWS_INFO_PATH = os.path.join(os.path.dirname(__file__), '..', 'crews', 'crew_info.json')

@st.cache_data
def load_crew_info() -> Dict[str, Dict[str, str]]:
    """Load and cache crew information from JSON file."""
    with open(CREWS_INFO_PATH, 'r') as f:
        return json.load(f)

def get_crew_names() -> list:
    """Return a list of available crew names."""
    return list(load_crew_info().keys())

def get_crew_description(crew_name: str) -> str:
    """Get the description for a specific crew."""
    crew_info = load_crew_info()
    return crew_info.get(crew_name, {}).get('description', 'No description available.')

def get_crew_classes() -> Dict[str, Dict[str, Any]]:
    """Return a dictionary of crew names and their corresponding information."""
    crew_info = load_crew_info()
    crew_classes = {}
    for crew_name, info in crew_info.items():
        module_name = info['module']
        module = importlib.import_module(f'src.crews.{module_name}')
        crew_classes[crew_name] = {
            'description': info['description'],
            'run_function': getattr(module, 'run_crew')
        }
    return crew_classes

def create_and_run_crew(crew_type: str, debug_mode: bool = False, **kwargs: Any) -> Any:
    """Create and run a specific crew."""
    crew_classes = get_crew_classes()
    if crew_type not in crew_classes:
        raise ValueError(f"Unknown crew type: {crew_type}")
    
    run_crew_function = crew_classes[crew_type]['run_function']
    
    result = run_crew_function(**kwargs)
    
    if debug_mode:
        st.write(f"Debug: Ran {crew_type} crew")
        st.write("Debug: Raw result:", result)
    
    return result
