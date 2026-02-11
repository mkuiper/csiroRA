import streamlit as st
import os
import sys
from pathlib import Path
import base64

# Add the project root to the Python path
project_root = Path(__file__).resolve().parents[1]
sys.path.append(str(project_root))

from dotenv import load_dotenv
from openai import OpenAI
from app.components.audio_helper import check_microphones, AudioRecorder, transcribe_audio
from app.components.quarto_helper import display_quarto_output
from src.utils.crew_factory import get_crew_names, get_crew_description, get_crew_classes, create_and_run_crew
from src.utils.llm_models import get_available_llms

def img_to_base64(img_path):
    with open(img_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode()

# Set page config first
st.set_page_config(
    page_title="CSIRO Research Assistant",
    page_icon="🧪",
    layout="wide"
)

# Get the directory of the current file
current_dir = os.path.dirname(os.path.abspath(__file__))
# Construct the path to the image files
logo_path = os.path.join(current_dir, "static", "images", "csiro_logo.png")
background_path = os.path.join(current_dir, "static", "images", "background.jpg")

# Convert images to base64
logo_base64 = img_to_base64(logo_path)
background_base64 = img_to_base64(background_path)

# Apply custom styling
st.markdown(
    f"""
    <style>
    .stApp {{
        background-image: linear-gradient(rgba(255, 255, 255, 0.94), rgba(255, 255, 255, 0.7)), url("data:image/jpg;base64,{background_base64}");
        background-size: cover;
    }}
    .content {{
        background-color: rgba(255, 255, 255, 0.8);
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 20px;
    }}
    .feature-box {{
        border: 1px solid #ddd;
        padding: 10px;
        border-radius: 5px;
        height: 100%;
        background-color: rgba(255, 255, 255, 0.9);
    }}
    </style>
    """,
    unsafe_allow_html=True
)

# Display header with logo
st.markdown(
    f"""
    <div style="display: flex; align-items: center; margin-bottom: 1rem;">
        <img src="data:image/png;base64,{logo_base64}" style="width: 120px; margin-right: 1rem;">
        <h1 style="margin: 0;">CSIRO Research Assistant</h1>
    </div>
    """,
    unsafe_allow_html=True
)

# Welcome section
st.markdown('<div class="content">', unsafe_allow_html=True)
st.write("""
Welcome to the CSIRO Research Assistant, powered by advanced AI crews that work collaboratively 
to accelerate your research process. Our platform utilizes specialized AI agents that combine 
expertise in literature review, data analysis, and research planning to deliver comprehensive 
insights for your research needs.
""")
st.markdown('</div>', unsafe_allow_html=True)

# Main Features Section
st.header("Main Features")
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown('<div class="feature-box">', unsafe_allow_html=True)
    st.subheader("Intelligent Research Crews")
    st.write("""
    Deploy specialized AI crews with distinct roles - from research analysts 
    to synthesis specialists. Each crew member brings focused expertise and 
    collaborates using advanced planning and memory systems to deliver 
    comprehensive research outcomes.
    """)
    if st.button("Explore Research Crews"):
        st.switch_page("pages/ai_research_crews.py")
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="feature-box">', unsafe_allow_html=True)
    st.subheader("Advanced Research Workflows")
    st.write("""
    Leverage our pipeline system for complex research tasks, enabling both 
    sequential and parallel execution of research workflows. Configure crews 
    with hierarchical or sequential processes to match your research needs.
    """)
    st.markdown('</div>', unsafe_allow_html=True)

with col3:
    st.markdown('<div class="feature-box">', unsafe_allow_html=True)
    st.subheader("Structured Research Outputs")
    st.write("""
    Receive research outputs in structured formats, from comprehensive literature 
    reviews to gap analyses. Our platform generates detailed reports with clear 
    citations, methodology explanations, and actionable insights.
    """)
    st.markdown('</div>', unsafe_allow_html=True)

# Getting Started Section
st.markdown('<div class="content">', unsafe_allow_html=True)
st.header("Getting Started")
st.write("""
1. **Select Your Research Crew**: Choose from specialized crews designed for different research tasks
2. **Configure Your Workflow**: Set up sequential or hierarchical processes based on your needs
3. **Define Parameters**: Specify research topics, keywords, and any specific requirements
4. **Review Outputs**: Analyze structured results and refine your research direction
""")
if st.button("Start Research Project"):
    st.switch_page("pages/ai_research_crews.py")
st.markdown('</div>', unsafe_allow_html=True)

# Available Research Crews Section
st.markdown('<div class="content">', unsafe_allow_html=True)
st.header("Available Research Crews")
col1, col2 = st.columns(2)
with col1:
    st.subheader("Research & Analysis")
    st.write("""
    - Topic Overview & Literature Review
    - Research Gap Analysis
    - Disease Mechanism Investigation
    - Protein Design & Analysis
    - Synthetic Chemistry Design
    - Risk Analysis
    """)
with col2:
    st.subheader("Discovery & Innovation")
    st.write("""
    - Software Discovery & Analysis
    - Expert & Funding Finder
    - Patent Search & Analysis
    - Innovation & Ideation
    - Competitive Analysis
    - Molecule Generation
    """)
if st.button("View All Crews"):
    st.switch_page("pages/view_crews.py")
st.markdown('</div>', unsafe_allow_html=True)

# Advanced Features Section
st.markdown('<div class="content">', unsafe_allow_html=True)
st.header("Advanced Features")
st.write("""
- **Memory Systems**: Enhance research continuity with short-term and long-term memory
- **Planning Capabilities**: AI crews that plan and adapt their research approach
- **Multiple LLM Support**: Choose from various language models for different tasks
- **Voice Input**: Interact naturally with research crews using voice commands
""")
st.markdown('</div>', unsafe_allow_html=True)

# Footer
st.markdown("---")
st.text("© 2024 CSIRO Research Assistant")
