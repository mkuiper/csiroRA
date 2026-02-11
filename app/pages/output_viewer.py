# app/pages/output_viewer.py
import streamlit as st
import json
import os
from pathlib import Path
import pandas as pd
import re
from ansi2html import Ansi2HTMLConverter


def get_output_directory():
    return str(Path.home() / "crewAI_output")

def load_json_file(file_path):
    try:
        with open(file_path, 'r') as file:
            return json.load(file)
    except json.JSONDecodeError:
        st.error(f"Error: {file_path} is not a valid JSON file.")
        return None
    except Exception as e:
        st.error(f"An error occurred while reading the file: {str(e)}")
        return None

def recursive_search(data, search_term, case_sensitive=False):
    results = []
    
    def search(item, path):
        if isinstance(item, dict):
            for k, v in item.items():
                search(v, path + [k])
        elif isinstance(item, list):
            for i, v in enumerate(item):
                search(v, path + [str(i)])
        elif isinstance(item, str):
            if case_sensitive:
                matches = list(re.finditer(re.escape(search_term), item))
            else:
                matches = list(re.finditer(re.escape(search_term), item, re.IGNORECASE))
            
            for match in matches:
                start = max(0, match.start() - 50)
                end = min(len(item), match.end() + 50)
                context = item[start:end]
                if not case_sensitive:
                    highlighted = re.sub(f'(?i){re.escape(search_term)}', lambda m: f'**{m.group()}**', context)
                else:
                    highlighted = re.sub(f'{re.escape(search_term)}', f'**{search_term}**', context)
                results.append((path, highlighted))
    
    search(data, [])
    return results

def render_markdown(content):
    st.markdown(content)

def compare_specific_fields(data1, data2):
    fields_to_compare = ['input_parameters', 'token_usage', 'llm']
    differences = {}

    for field in fields_to_compare:
        if field in data1 or field in data2:
            differences[field] = {
                'file1': data1.get(field),
                'file2': data2.get(field)
            }

    return differences


def show_field_comparison(field, value1, value2, file1_name, file2_name):
    st.subheader(f"Comparing '{field}'")
    col1, col2 = st.columns(2)
    
    with col1:
        st.write(file1_name)
        st.json(value1)
    
    with col2:
        st.write(file2_name)
        st.json(value2)
    
    st.markdown("---")

def show_file_comparison(data, comparison_data, selected_file, comparison_file):
    st.header("File Comparison")
    
    differences = compare_specific_fields(data, comparison_data)
    
    for field, values in differences.items():
        if values['file1'] != values['file2']:
            show_field_comparison(field, values['file1'], values['file2'], selected_file, comparison_file)
        else:
            st.info(f"No differences found in '{field}'")

def download_section(content, filename):
    st.download_button(
        label=f"Download {filename}",
        data=content,
        file_name=filename,
        mime="text/plain"
    )

def ansi_to_html(text):
    converter = Ansi2HTMLConverter(inline=True)
    html = converter.convert(text)
    return html

def color_agent_chatter(text):
    COLORS = {
        'agent': '#8B0000',  # Dark Red
        'task': '#008B8B',   # Dark Cyan
        'tool': '#B8860B',   # Dark Goldenrod
        'output': '#2F4F4F'  # Dark Slate Gray
    }

    def color_replace(match):
        tag = match.group(1).lower()
        content = match.group(2)
        if tag in COLORS:
            return f'<span style="color: {COLORS[tag]};">{content}</span>'
        return match.group(0)

    colored_text = re.sub(r'\[(\w+)\](.*?)\[/\1\]', color_replace, text)
    return colored_text

def process_terminal_output(text):
    # Add line breaks before key phrases
    text = re.sub(r'(^|\n)(#+ (?:Agent|Task|Thought|Tool Input|Tool Output):)', r'\1\n\2', text)
    
    # Convert ANSI codes to HTML
    converter = Ansi2HTMLConverter(inline=True)
    html = converter.convert(text)
    
    return html

def show():
    # Get query parameters using the new method
    query_params = st.query_params
    
    # If we have a file parameter, use it to set the session state
    if 'file' in query_params:
        file_path = query_params['file']
        st.session_state['selected_file'] = file_path
        st.session_state['current_dir'] = str(Path(file_path).parent)
    
    # Check if we have a specific file to display
    if 'selected_file' in st.session_state:
        file_path = st.session_state['selected_file']
        current_dir = str(Path(file_path).parent)
        st.session_state.current_dir = current_dir

        st.title("CrewAI Output Viewer")
        st.subheader(f"Current Directory: {current_dir}")

        # Display directory navigation in sidebar
        st.sidebar.header("Current Directory")
        st.sidebar.text(current_dir)

        st.sidebar.header("Directory Navigation")
        if st.sidebar.button("📁 Parent Directory"):
            parent_dir = str(Path(current_dir).parent)
            if os.path.exists(parent_dir) and parent_dir != current_dir:
                st.session_state.current_dir = parent_dir
                st.rerun()

        # Display the file contents
        data = load_json_file(file_path)
        if data is not None:
            st.subheader(f"Viewing: {Path(file_path).name}")
            
            if 'expanded' not in st.session_state:
                st.session_state.expanded = {}

            if st.button("Collapse/Expand All"):
                for key in data.keys():
                    st.session_state.expanded[key] = not st.session_state.expanded.get(key, False)

            st.header("File Content")

            for key in data.keys():
                if key not in st.session_state.expanded:
                    st.session_state.expanded[key] = False

                with st.expander(key, expanded=st.session_state.expanded[key]):
                    if key == 'terminal_output':
                        st.markdown("### Terminal Output")
                        processed_text = process_terminal_output(data[key])
                        st.markdown(f'<pre style="white-space: pre-wrap; word-wrap: break-word; background-color: #0E1117; padding: 10px; border-radius: 5px;">{processed_text}</pre>', unsafe_allow_html=True)
                        download_section(data[key], f"{key}.txt")
                    elif key == 'tasks_output':
                        for i, task in enumerate(data[key]):
                            st.subheader(f"Task {i+1}")
                            st.write("Description:", task.get('description', 'No description available'))
                            st.markdown("**Output:**")
                            render_markdown(task.get('raw', 'No output available'))
                            download_section(task.get('raw', ''), f"task_{i+1}_output.md")
                    elif isinstance(data[key], str):
                        render_markdown(data[key])
                    else:
                        st.json(data[key])
                    
                    if isinstance(data[key], str):
                        download_section(data[key], f"{key}.md")

            # Add download button for full JSON
            st.download_button(
                label="Download Full JSON",
                data=json.dumps(data, indent=2),
                file_name=Path(file_path).name,
                mime="application/json"
            )

        # Clear the selected file from session state after displaying
        if st.sidebar.button("Return to File Browser"):
            st.session_state.pop('selected_file', None)
            st.rerun()

    else:
        # Normal file browsing functionality
        st.title("CrewAI Output Viewer")

        current_dir = st.session_state.get('current_dir', get_output_directory())
        st.session_state.current_dir = current_dir

        st.subheader(f"Current Directory: {st.session_state.current_dir}")

        st.sidebar.header("Current Directory")
        st.sidebar.text(current_dir)

        st.sidebar.header("Directory Navigation")
        if st.sidebar.button("📁 Parent Directory"):
            parent_dir = str(Path(current_dir).parent)
            if os.path.exists(parent_dir) and parent_dir != current_dir:
                st.session_state.current_dir = parent_dir
                st.rerun()

        subdirs = [d for d in os.listdir(current_dir) if os.path.isdir(os.path.join(current_dir, d))]
        selected_subdir = st.sidebar.selectbox("Select Subdirectory", [""] + subdirs)
        if selected_subdir:
            new_dir = os.path.join(current_dir, selected_subdir)
            if new_dir != current_dir:
                st.session_state.current_dir = new_dir
                st.rerun()

        json_files = [f for f in os.listdir(current_dir) if f.endswith('.json')]

        # Add a toggle for sort order
        sort_order = st.radio("Sort Order", ("Descending", "Ascending"))

        # Sort files by name
        json_files.sort(reverse=(sort_order == "Descending"))

        if not json_files:
            st.warning("No output files found in the current directory.")
            return

        # Display file selection
        selected_file = st.selectbox("Select a CrewAI output file:", json_files)
        file_path = os.path.join(current_dir, selected_file)
        data = load_json_file(file_path)

        if data is None:
            return

        if 'expanded' not in st.session_state:
            st.session_state.expanded = {}

        if st.button("Collapse/Expand All"):
            for key in data.keys():
                st.session_state.expanded[key] = not st.session_state.expanded.get(key, False)

        st.header("File Content")

        for key in data.keys():
            if key not in st.session_state.expanded:
                st.session_state.expanded[key] = False

            with st.expander(key, expanded=st.session_state.expanded[key]):
                if key == 'terminal_output':
                    st.markdown("### Terminal Output")
                    processed_text = process_terminal_output(data[key])
                    st.markdown(f'<pre style="white-space: pre-wrap; word-wrap: break-word; background-color: #0E1117; padding: 10px; border-radius: 5px;">{processed_text}</pre>', unsafe_allow_html=True)
                    download_section(data[key], f"{key}.txt")
                elif key == 'tasks_output':
                    for i, task in enumerate(data[key]):
                        st.subheader(f"Task {i+1}")
                        st.write("Description:", task.get('description', 'No description available'))
                        st.markdown("**Output:**")
                        render_markdown(task.get('raw', 'No output available'))
                        download_section(task.get('raw', ''), f"task_{i+1}_output.md")
                elif isinstance(data[key], str):
                    render_markdown(data[key])
                else:
                    st.json(data[key])
                
                if isinstance(data[key], str):
                    download_section(data[key], f"{key}.md")

        st.download_button(
            label="Download Full JSON",
            data=json.dumps(data, indent=2),
            file_name=selected_file,
            mime="application/json"
        )


if __name__ == "__main__":
    show()
