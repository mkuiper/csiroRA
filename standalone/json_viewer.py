import streamlit as st
import json
import os
from pathlib import Path
import sys

# Add the parent directory to Python path to import shared utilities
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils.file_utils import load_json_file

def get_directory_structure(path: Path, max_depth: int = 3) -> dict:
    """Create a nested dictionary representing the directory structure."""
    structure = {}
    try:
        for item in path.iterdir():
            if item.is_dir() and max_depth > 0:
                structure[str(item.name)] = get_directory_structure(item, max_depth - 1)
            elif item.is_file() and item.suffix.lower() == '.json':
                structure[str(item.name)] = "file"
    except PermissionError:
        return {"error": "Permission denied"}
    return structure

def display_json_viewer():
    st.set_page_config(
        page_title="JSON Output Viewer",
        page_icon="📄",
        layout="wide"
    )
    
    st.title("JSON Output Viewer 📄")
    
    # File navigation sidebar
    st.sidebar.header("File Navigation")
    
    # Initialize session state for current directory
    if 'current_dir' not in st.session_state:
        st.session_state.current_dir = str(Path.home())
    
    # Parent directory navigation
    current_path = Path(st.session_state.current_dir)
    if st.sidebar.button("⬆️ Parent Directory"):
        st.session_state.current_dir = str(current_path.parent)
        st.rerun()
    
    # Quick access shortcuts
    st.sidebar.subheader("Quick Access")
    shortcuts = {
        "🏠 Home": str(Path.home()),
        "💻 Current Working Dir": str(Path.cwd()),
        "📁 Documents": str(Path.home() / "Documents"),
        "💾 Downloads": str(Path.home() / "Downloads"),
        "🔬 CSIRO Research": str(Path.home() / "CSIRO_Research_Assistant")
    }
    
    for label, path in shortcuts.items():
        if Path(path).exists() and st.sidebar.button(label):
            st.session_state.current_dir = path
            st.rerun()
    
    # Custom path input
    custom_path = st.sidebar.text_input(
        "Custom Path",
        value=st.session_state.current_dir,
        help="Enter a directory path manually"
    )
    if custom_path != st.session_state.current_dir and Path(custom_path).exists():
        st.session_state.current_dir = custom_path
        st.rerun()
    
    # Display current path
    st.sidebar.markdown(f"**Current Directory:**")
    st.sidebar.code(st.session_state.current_dir, language="bash")
    
    try:
        current_path = Path(st.session_state.current_dir)
        
        # Directory contents
        st.sidebar.markdown("### Directory Contents")
        
        # Display directories first in sidebar
        dirs = [d for d in current_path.iterdir() if d.is_dir()]
        files = [f for f in current_path.iterdir() if f.is_file() and f.suffix.lower() == '.json']
        
        # Directory navigation in sidebar
        if dirs:
            st.sidebar.markdown("#### 📁 Directories")
            for d in sorted(dirs):
                if st.sidebar.button(f"📁 {d.name}"):
                    st.session_state.current_dir = str(d)
                    st.rerun()
        
        # Move file selection to main window
        if files:
            # Add sort order selection with alphabetical as default
            col1, col2 = st.columns([3, 1])
            with col2:
                sort_options = ("Alphabetical ↓", "Alphabetical ↑", "Newest First", "Oldest First")
                sort_order = st.radio("Sort Order", sort_options, index=0)
            
            # Sort files based on selected order
            if sort_order == "Alphabetical ↓":
                files = sorted(files, key=lambda x: x.name.lower())
            elif sort_order == "Alphabetical ↑":
                files = sorted(files, key=lambda x: x.name.lower(), reverse=True)
            elif sort_order == "Newest First":
                files = sorted(files, key=lambda x: x.stat().st_mtime, reverse=True)
            else:  # Oldest First
                files = sorted(files, key=lambda x: x.stat().st_mtime)
            
            with col1:
                selected_file = st.selectbox(
                    "Select a JSON file to view",
                    options=files,
                    format_func=lambda x: f"📄 {x.name}"
                )
            
            st.divider()  # Add visual separation
            
            if selected_file:
                # Main content area
                data = load_json_file(selected_file)
                
                # Initialize session state for expanded sections
                if 'expanded' not in st.session_state:
                    st.session_state.expanded = {}
                
                col1, col2 = st.columns([3, 1])
                
                with col2:
                    # View options
                    view_option = st.radio(
                        "View Format",
                        options=["Pretty", "Raw", "Tree"],
                        index=0
                    )
                    
                    # Collapse/Expand All button
                    if st.button("Collapse/Expand All"):
                        default_state = not any(st.session_state.expanded.values())
                        for key in data.keys():
                            st.session_state.expanded[key] = default_state
                    
                    # Search functionality
                    search_term = st.text_input("Search in JSON", "")
                    
                    # File info
                    st.markdown("### File Info")
                    file_stats = selected_file.stat()
                    st.markdown(f"""
                    - Size: {file_stats.st_size / 1024:.1f} KB
                    - Modified: {file_stats.st_mtime}
                    - Created: {file_stats.st_ctime}
                    """)
                    
                    # Download buttons
                    st.download_button(
                        label="Download JSON",
                        data=json.dumps(data, indent=2),
                        file_name=selected_file.name,
                        mime="application/json"
                    )
                
                with col1:
                    st.subheader(f"Viewing: {selected_file.name}")
                    
                    # Display content based on data type
                    if isinstance(data, dict):
                        for key in data.keys():
                            # Initialize expansion state if not exists
                            if key not in st.session_state.expanded:
                                st.session_state.expanded[key] = False
                            
                            with st.expander(key, expanded=st.session_state.expanded[key]):
                                if key == 'terminal_output':
                                    st.markdown("### Terminal Output")
                                    st.text(data[key])
                                elif key == 'tasks_output':
                                    for i, task in enumerate(data[key]):
                                        st.subheader(f"Task {i+1}")
                                        st.write("Description:", task.get('description', 'No description available'))
                                        st.markdown("**Output:**")
                                        st.markdown(task.get('raw', 'No output available'))
                                elif isinstance(data[key], str):
                                    st.markdown(data[key])
                                else:
                                    if view_option == "Pretty":
                                        st.json(data[key])
                                    elif view_option == "Raw":
                                        st.code(json.dumps(data[key], indent=2), language="json")
                                    else:  # Tree view
                                        display_tree(data[key], search_term=search_term)
                                
                                # Add section-specific download button
                                if isinstance(data[key], (str, dict, list)):
                                    st.download_button(
                                        label=f"Download {key}",
                                        data=json.dumps(data[key], indent=2) if isinstance(data[key], (dict, list)) else data[key],
                                        file_name=f"{key}.{'json' if isinstance(data[key], (dict, list)) else 'txt'}",
                                        mime="application/json" if isinstance(data[key], (dict, list)) else "text/plain"
                                    )
                    else:
                        st.json(data)
        else:
            st.info("No JSON files found in the current directory.")
    
    except Exception as e:
        st.error(f"Error: {str(e)}")

if __name__ == "__main__":
    display_json_viewer() 