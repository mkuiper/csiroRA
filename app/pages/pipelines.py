import streamlit as st
import os
from pathlib import Path
import base64

def img_to_base64(img_path):
    with open(img_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode()

def show():
    st.set_page_config(
        page_title="CSIRO Research Assistant - Pipelines",
        page_icon="🧪",
        layout="wide"
    )

    # Get the path to the image files
    current_dir = Path(__file__).resolve().parent
    app_dir = current_dir.parent  # Go up one level to the 'app' directory
    logo_path = app_dir / "static" / "images" / "csiro_logo.png"
    image_path = app_dir / "static" / "images" / "ai_research_background.jpg"

    # Convert images to base64
    logo_base64 = img_to_base64(logo_path)
    background_image = img_to_base64(image_path)

    # Apply styles and add logo
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: linear-gradient(rgba(255, 255, 255, 0.94), rgba(255, 255, 255, 0.9)), url("data:image/jpg;base64,{background_image}");
            background-size: cover;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }}
        .content {{
            background-color: rgba(255, 255, 255, 0.8);
            padding: 20px;
            border-radius: 10px;
        }}
        .big-font {{
            font-size: 20px !important;
            font-weight: bold;
        }}
        .stButton>button {{
            background-color: #4CAF50;
            color: white;
            font-size: 18px;
            padding: 10px 24px;
        }}
        </style>
        <div style="display: flex; align-items: center; margin-bottom: 1rem;">
            <img src="data:image/png;base64,{logo_base64}" style="width: 80px; margin-right: 1rem;">
            <h1 style="margin: 0;">AI Research Pipelines (Coming Soon)</h1>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown('<div class="content">', unsafe_allow_html=True)

    st.markdown("""
    ## What are AI Research Pipelines?

    AI Research Pipelines are structured workflows that allow for the sequential or parallel execution of multiple AI crews. They provide a way to organize complex research processes involving multiple stages, where the output of one stage can serve as input for subsequent stages.

    ### Key Concepts:

    1. **Stages**: Distinct parts of the pipeline, which can be either sequential (a single crew) or parallel (multiple crews executing concurrently).
    2. **Kickoff**: A specific execution of the pipeline for a given set of inputs.
    3. **Branch**: Parallel executions within a stage (e.g., concurrent crew operations).
    4. **Trace**: The journey of an individual input through the entire pipeline, capturing the path and transformations it undergoes.

    ### Example Pipeline Structure:

    ```
    crew1 >> [crew2, crew3] >> crew4
    ```

    This represents a pipeline with three stages:
    1. A sequential stage (crew1)
    2. A parallel stage with two branches (crew2 and crew3 executing concurrently)
    3. Another sequential stage (crew4)

    ### Benefits of Using Pipelines:

    - Sequence complex operations
    - Enable parallel processing for increased efficiency
    - Manage and break down large tasks into smaller, manageable steps
    - Improve reproducibility and consistency in research workflows

    Stay tuned for the full implementation of AI Research Pipelines in our system!
    """)

    st.info("This feature is currently under development. Check back soon for updates!")

    # Placeholder for future pipeline configuration
    st.markdown("## Pipeline Configuration (Preview)")
    st.selectbox("Select Pipeline Type", ["Literature Review", "Data Analysis", "Market Research"])
    st.number_input("Number of Stages", min_value=1, max_value=10, value=3)
    st.text_area("Input Data (JSON format)", height=100)

    # Placeholder for future tool selection
    st.sidebar.markdown("## Available Tools (Coming Soon)")
    st.sidebar.checkbox("Web Search Tool", disabled=True)
    st.sidebar.checkbox("Data Analysis Tool", disabled=True)
    st.sidebar.checkbox("File Reader Tool", disabled=True)
    st.sidebar.checkbox("Text Summarizer Tool", disabled=True)

    # Placeholder button
    st.button("Launch Pipeline (Not Yet Active)", disabled=True)

    st.markdown('</div>', unsafe_allow_html=True)

    # Footer
    st.markdown("---")
    st.text("© 2024 CSIRO Research Assistant")

# Call the show function
if __name__ == "__main__":
    show()
    # Footer
    st.markdown("---")
    st.text("© 2024 CSIRO Research Assistant. Background images by David Goodsell.")
