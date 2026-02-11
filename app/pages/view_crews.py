import streamlit as st
import json
import os
from pathlib import Path
from collections import defaultdict
import re

# Set page config
st.set_page_config(
    page_title="CSIRO Research Assistant - Crew Viewer",
    page_icon="🧪",
    layout="wide"
)

# Load crew information
def load_crew_info():
    crews_file = Path(__file__).parents[2] / "src" / "crews" / "crew_info.json"
    with open(crews_file, 'r') as f:
        return json.load(f)

# Load crew implementation
def load_crew_implementation(module_name):
    try:
        crew_file = Path(__file__).parents[2] / "src" / "crews" / f"{module_name}.py"
        with open(crew_file, 'r') as f:
            return f.read()
    except Exception as e:
        return f"Error loading crew implementation: {str(e)}"

# Automatically categorize crews based on their names and descriptions
def categorize_crews(crews_data):
    # Define category keywords
    categories = {
        "Analysis & Review": ["analysis", "review", "overview", "assessment", "evaluation"],
        "Discovery & Innovation": ["discovery", "innovation", "finder", "generation", "design"],
        "Scientific Research": ["protein", "chemistry", "mechanism", "scientific", "biological"],
        "Strategic Analysis": ["strategic", "competitive", "patent", "funding", "market"]
    }
    
    # Initialize defaultdict for categorized crews
    categorized = defaultdict(list)
    
    # Helper function to score crew against category
    def get_category_score(crew_name, description, category_keywords):
        text = f"{crew_name} {description}".lower()
        return sum(1 for keyword in category_keywords if keyword.lower() in text)
    
    # Categorize each crew
    for crew_name, crew_info in crews_data.items():
        # Score crew against each category
        scores = {
            category: get_category_score(crew_name, crew_info['description'], keywords)
            for category, keywords in categories.items()
        }
        
        # Assign to highest scoring category, or "Other" if no matches
        best_category = max(scores.items(), key=lambda x: x[1])
        if best_category[1] > 0:
            categorized[best_category[0]].append(crew_name)
        else:
            categorized["Other Tools"].append(crew_name)
    
    # Sort crews within each category
    for category in categorized:
        categorized[category].sort()
    
    return dict(categorized)

# Custom CSS
st.markdown("""
<style>
    .crew-card {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin-bottom: 20px;
    }
    .crew-title {
        color: #2c3e50;
        font-size: 1.3em;
        margin-bottom: 10px;
        border-bottom: 2px solid #3498db;
        padding-bottom: 5px;
    }
    .crew-description {
        color: #34495e;
        font-size: 1em;
        line-height: 1.5;
        margin-bottom: 15px;
    }
    .category-header {
        background-color: #f8f9fa;
        padding: 10px;
        border-radius: 5px;
        margin-bottom: 20px;
        color: #2c3e50;
    }
    .crew-count {
        font-size: 0.9em;
        color: #666;
        float: right;
    }
    .implementation-view {
        margin-top: 20px;
        padding: 20px;
        background-color: #f8f9fa;
        border-radius: 5px;
    }
    .search-box {
        margin-bottom: 20px;
    }
</style>
""", unsafe_allow_html=True)

# Page header
st.title("AI Research Crews")
st.write("""
Explore our specialized AI research crews. Each crew consists of multiple AI agents working together
to accomplish specific research tasks. Select a crew type to view its capabilities and composition.
You can also view the actual implementation code for each crew.
""")

# Load crews
crews = load_crew_info()

# Add search functionality
search_query = st.text_input("Search Crews", "", help="Search by crew name or description")

# Filter crews based on search
if search_query:
    filtered_crews = {
        name: info for name, info in crews.items()
        if search_query.lower() in name.lower() or search_query.lower() in info['description'].lower()
    }
else:
    filtered_crews = crews

# Categorize crews
categorized_crews = categorize_crews(filtered_crews)

# Display total number of crews
total_crews = len(filtered_crews)
st.markdown(f"<div class='crew-count'>Total Crews Available: {total_crews}</div>", unsafe_allow_html=True)

# Create tabs for different categories
tabs = st.tabs(list(categorized_crews.keys()))

# Session state for tracking which crew's implementation to show
if 'selected_crew' not in st.session_state:
    st.session_state.selected_crew = None

# Display crews by category
for tab, (category, crew_list) in zip(tabs, categorized_crews.items()):
    with tab:
        st.markdown(f"""
        <h3 class='category-header'>
            {category}
            <span class='crew-count'>{len(crew_list)} crews</span>
        </h3>
        """, unsafe_allow_html=True)
        
        # Create columns for crew cards
        cols = st.columns(2)
        col_idx = 0
        
        for crew_name in crew_list:
            with cols[col_idx]:
                crew_info = crews[crew_name]
                st.markdown(f"""
                <div class='crew-card'>
                    <div class='crew-title'>{crew_name}</div>
                    <div class='crew-description'>{crew_info['description']}</div>
                </div>
                """, unsafe_allow_html=True)
                
                # Add View Implementation button
                if st.button(f"View Implementation", key=f"view_{crew_name}"):
                    st.session_state.selected_crew = crew_name
            
            # Toggle between columns
            col_idx = (col_idx + 1) % 2

# Display selected crew implementation
if st.session_state.selected_crew:
    st.markdown("---")
    st.markdown(f"<h3>Implementation: {st.session_state.selected_crew}</h3>", unsafe_allow_html=True)
    
    crew_info = crews[st.session_state.selected_crew]
    implementation = load_crew_implementation(crew_info['module'])
    
    # Add copy button and close button in the same row
    col1, col2 = st.columns([1, 9])
    with col1:
        if st.button("Close", key="close_implementation"):
            st.session_state.selected_crew = None
            st.rerun()
    
    # Display the implementation code with syntax highlighting
    st.code(implementation, language="python")

# Additional Information Section
st.markdown("---")
st.header("Working with Research Crews")
col1, col2 = st.columns(2)

with col1:
    st.subheader("Crew Features")
    st.write("""
    - **Multi-Agent Collaboration**: Each crew consists of specialized AI agents working together
    - **Flexible Workflows**: Choose between sequential and hierarchical processes
    - **Memory Systems**: Crews maintain context throughout their research tasks
    - **Structured Outputs**: Receive well-organized, formatted research results
    """)

with col2:
    st.subheader("Using Crews")
    st.write("""
    1. Select a crew based on your research needs
    2. Provide research topics and keywords
    3. Configure workflow preferences
    4. Review and iterate on results
    """)

# Footer with back navigation
st.markdown("---")
if st.button("← Back to Home"):
    st.switch_page("Home.py")

