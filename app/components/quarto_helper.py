import streamlit as st
import subprocess
import tempfile
import os

def display_quarto_output(quarto_md):
    # Create a temporary file to store the Quarto markdown
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.qmd') as temp_file:
        temp_file.write(quarto_md)
        temp_file_path = temp_file.name

    # Use Quarto CLI to convert the markdown to HTML
    output_path = os.path.splitext(temp_file_path)[0] + '.html'
    try:
        subprocess.run(['quarto', 'render', temp_file_path, '--to', 'html', '-o', output_path], check=True)
    except subprocess.CalledProcessError as e:
        st.error(f"Error converting Quarto markdown to HTML: {e}")
        return
    except FileNotFoundError:
        st.error("Quarto CLI not found. Please make sure Quarto is installed and available in your system PATH.")
        return

    # Read the HTML file
    try:
        with open(output_path, 'r') as html_file:
            html_content = html_file.read()

        # Display the HTML content
        st.components.v1.html(html_content, height=600, scrolling=True)
    except FileNotFoundError:
        st.error("Generated HTML file not found.")
    finally:
        # Clean up temporary files
        os.unlink(temp_file_path)
        if os.path.exists(output_path):
            os.unlink(output_path)


