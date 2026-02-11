import os
import json
from typing import Dict, Optional

# Get absolute paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))  # Go up to project root
CREWS_DIR = os.path.join(BASE_DIR, 'src', 'crews')
CREWS_INFO_PATH = os.path.join(CREWS_DIR, 'crew_info.json')

def extract_crew_description(file_path: str) -> Optional[str]:
    """Extract CREW_DESCRIPTION from a Python file using simple string parsing."""
    try:
        with open(file_path, 'r') as f:
            content = f.read()
            
            # Find the CREW_DESCRIPTION using string operations
            start_marker = 'CREW_DESCRIPTION = """'
            end_marker = '"""'
            
            start_idx = content.find(start_marker)
            if start_idx == -1:
                # Try with single quotes
                start_marker = "CREW_DESCRIPTION = '''"
                end_marker = "'''"
                start_idx = content.find(start_marker)
                
            if start_idx != -1:
                start_idx += len(start_marker)
                end_idx = content.find(end_marker, start_idx)
                if end_idx != -1:
                    return content[start_idx:end_idx].strip()
        return None
    except Exception as e:
        print(f"Error extracting CREW_DESCRIPTION: {e}")
        return None

def has_run_crew_function(file_path: str) -> bool:
    """Check if file contains a run_crew function using simple string search."""
    try:
        with open(file_path, 'r') as f:
            content = f.read()
            return 'def run_crew' in content
    except Exception as e:
        print(f"Error checking for run_crew function: {e}")
        return False

def generate_crew_info() -> Dict[str, Dict[str, str]]:
    """Generate crew information from .py files in the crews directory."""
    crew_info = {}
    
    # Ensure the crews directory exists
    if not os.path.exists(CREWS_DIR):
        print(f"Crews directory not found at: {CREWS_DIR}")
        return crew_info

    # Create a list to store crews before sorting
    crews = []
    
    for filename in os.listdir(CREWS_DIR):
        if filename.endswith('.py') and filename != '__init__.py':
            module_name = filename[:-3]  # Remove '.py'
            file_path = os.path.join(CREWS_DIR, filename)
            
            try:
                # Extract crew description and check for run_crew function
                crew_description = extract_crew_description(file_path)
                has_run_crew = has_run_crew_function(file_path)
                
                if crew_description is not None and has_run_crew:
                    crew_name = module_name.replace('_', ' ').title()
                    crews.append((crew_name, {
                        'description': crew_description,
                        'module': module_name
                    }))
                    print(f"Successfully processed crew: {crew_name}")
                else:
                    if crew_description is None:
                        print(f"No CREW_DESCRIPTION found in {module_name}")
                    if not has_run_crew:
                        print(f"No run_crew function found in {module_name}")
            except Exception as e:
                print(f"Error processing {module_name}: {e}")
    
    # Sort crews alphabetically and create ordered dictionary
    sorted_crews = sorted(crews, key=lambda x: x[0].lower())
    crew_info = {name: info for name, info in sorted_crews}
    
    return crew_info

def update_crew_info():
    """Update the crew_info.json file with the latest crew information."""
    crew_info = generate_crew_info()
    
    # Ensure the directory exists
    os.makedirs(os.path.dirname(CREWS_INFO_PATH), exist_ok=True)
    
    with open(CREWS_INFO_PATH, 'w') as f:
        json.dump(crew_info, f, indent=2)
    print(f"Crew information updated successfully. File saved at: {CREWS_INFO_PATH}")

if __name__ == "__main__":
    update_crew_info()
