# app/pages/file_manager.py
import streamlit as st
import os
from pathlib import Path
import zipfile
import tempfile

def get_default_directory():
    return str(Path.home() / "CSIRO_Research_Assistant")

def is_markdown_file(file_path):
    return Path(file_path).suffix.lower() in ['.md', '.markdown']

def show():
    st.title("File Manager")

    # Set base directory to user's home directory
    base_dir = str(Path.home())

    # Create a default directory for the research assistant if it doesn't exist
    default_dir = get_default_directory()
    Path(default_dir).mkdir(parents=True, exist_ok=True)

    # State management for current directory
    if 'current_dir' not in st.session_state:
        st.session_state.current_dir = default_dir

    # State management for file view toggles
    if 'file_toggles' not in st.session_state:
        st.session_state.file_toggles = {}

    # State management for file renaming
    if 'file_to_rename' not in st.session_state:
        st.session_state.file_to_rename = None

    # Directory navigation
    st.sidebar.header("Directory Navigation")
    if st.sidebar.button("📁 Home Directory"):
        st.session_state.current_dir = base_dir
        st.rerun()
    if st.sidebar.button("📁 CSIRO Research Directory"):
        st.session_state.current_dir = default_dir
        st.rerun()
    if st.sidebar.button("📁 Parent Directory") and st.session_state.current_dir != base_dir:
        st.session_state.current_dir = str(Path(st.session_state.current_dir).parent)
        st.rerun()

    if st.sidebar.button("Return to AI Research Crews"):
        st.switch_page("pages/ai_research_crews.py")

    # Display current directory
    st.subheader(f"Current Directory: {st.session_state.current_dir}")

    # Create new directory
    new_dir_name = st.text_input("Create new directory")
    if st.button("Create Directory") and new_dir_name:
        new_dir_path = Path(st.session_state.current_dir) / new_dir_name
        if not new_dir_path.exists():
            new_dir_path.mkdir(parents=True)
            st.success(f"Directory '{new_dir_name}' created successfully.")
            st.rerun()
        else:
            st.warning(f"Directory '{new_dir_name}' already exists.")

    # File uploader
    uploaded_files = st.file_uploader("Upload files", accept_multiple_files=True)
    if uploaded_files:
        for uploaded_file in uploaded_files:
            file_path = Path(st.session_state.current_dir) / uploaded_file.name
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
        st.success(f"Uploaded {len(uploaded_files)} file(s) successfully.")
        st.rerun()

    # List directory contents
    current_path = Path(st.session_state.current_dir)
    items = list(current_path.iterdir())
    items.sort(key=lambda x: (not x.is_dir(), x.name.lower()))

    # Display directories
    st.subheader("Directories")
    dirs = [item for item in items if item.is_dir()]
    if dirs:
        cols = st.columns(3)
        for i, dir_item in enumerate(dirs):
            with cols[i % 3]:
                if st.button(f"📁 {dir_item.name}", key=f"dir_{dir_item}"):
                    st.session_state.current_dir = str(dir_item)
                    st.rerun()
    else:
        st.write("No subdirectories.")

    # Display files
    st.subheader("Files")
    files = [item for item in items if item.is_file()]
    if files:
        for file_item in files:
            col1, col2, col3, col4 = st.columns([3, 1, 1, 1])
            with col1:
                st.write(f"📄 {file_item.name}")
            with col2:
                if st.button("View/Hide", key=f"toggle_{file_item}"):
                    if str(file_item) in st.session_state.file_toggles:
                        st.session_state.file_toggles[str(file_item)] = not st.session_state.file_toggles[str(file_item)]
                    else:
                        st.session_state.file_toggles[str(file_item)] = True
            with col3:
                with open(file_item, "rb") as f:
                    st.download_button(
                        label="Download",
                        data=f,
                        file_name=file_item.name,
                        mime="application/octet-stream",
                        key=f"download_{file_item}"
                    )
            with col4:
                if st.button("Rename", key=f"rename_{file_item}"):
                    st.session_state.file_to_rename = str(file_item)
                    st.rerun()

            if st.session_state.file_to_rename == str(file_item):
                new_name = st.text_input("New name", file_item.name, key=f"new_name_{file_item}")
                col1, col2 = st.columns(2)
                with col1:
                    if st.button("Confirm", key=f"confirm_{file_item}"):
                        try:
                            new_path = file_item.parent / new_name
                            os.rename(file_item, new_path)
                            st.success(f"File renamed to {new_name}")
                            st.session_state.file_to_rename = None
                            st.rerun()
                        except Exception as e:
                            st.error(f"Error renaming file: {e}")
                with col2:
                    if st.button("Cancel", key=f"cancel_{file_item}"):
                        st.session_state.file_to_rename = None
                        st.rerun()

            if str(file_item) in st.session_state.file_toggles and st.session_state.file_toggles[str(file_item)]:
                try:
                    with open(file_item, "r") as f:
                        content = f.read()
                    if is_markdown_file(file_item):
                        st.markdown(content)
                    else:
                        st.text_area("File Content", content, height=400, key=f"content_{file_item}")
                except Exception as e:
                    st.error(f"Unable to read file: {e}")
    else:
        st.write("No files in this directory.")

    # Bulk download option
    if files:
        st.subheader("Bulk Download")
        if st.button("Download All Files as ZIP"):
            with tempfile.TemporaryDirectory() as tmpdir:
                zip_path = Path(tmpdir) / "files.zip"
                with zipfile.ZipFile(zip_path, "w") as zipf:
                    for file in files:
                        zipf.write(file, arcname=file.name)
                with open(zip_path, "rb") as f:
                    st.download_button(
                        label="Download ZIP",
                        data=f,
                        file_name="files.zip",
                        mime="application/zip"
                    )

# Call the show function
if __name__ == "__main__":
    show()
