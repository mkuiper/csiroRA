import streamlit as st
import json

def display_link_catalog(link_catalog):
    """Display link catalog with clickable links and titles."""
    if not link_catalog:
        return
        
    st.subheader("Link Catalog")
    
    # Define category display names
    category_names = {
        "academic_sources": "Academic Sources",
        "industry_sources": "Industry Sources",
        "research_papers": "Research Papers",
        "data_sources": "Data Sources",
        "other_sources": "Other Sources",
        "terminal_links": "Additional Links Found"
    }
    
    # Display each category
    for category, entries in link_catalog.items():
        if entries:  # Only show non-empty categories
            with st.expander(f"{category_names.get(category, category)} ({len(entries)})"):
                for entry in entries:
                    if isinstance(entry, dict):
                        title = entry.get("title", "Untitled")
                        url = entry.get("url", "")
                        source_type = entry.get("source_type", "")
                        
                        # Display title and clickable link
                        st.markdown(f"**{title}**")
                        st.markdown(f"[{url}]({url})")
                        if source_type:
                            st.caption(f"Type: {source_type}")
                        st.markdown("---")
                    else:
                        # Handle legacy format where entry is just a URL string
                        st.markdown(f"[{entry}]({entry})")
                        st.markdown("---")

def crew_output_inspector(crew_output):
    st.header("CrewOutput Inspector")

    # Display LLM Details
    if 'llm_details' in crew_output:
        st.subheader("LLM Details")
        st.json(crew_output['llm_details'])

    # Display Link Catalog with clickable links
    if 'link_catalog' in crew_output:
        display_link_catalog(crew_output['link_catalog'])

    # Display Raw Output
    if 'raw_output' in crew_output:
        st.subheader("Raw Output")
        st.text_area("", crew_output['raw_output'], height=200)

    # Display Token Usage
    if 'token_usage' in crew_output:
        st.subheader("Token Usage")
        st.json(crew_output['token_usage'])

    # Display Tasks Output
    if 'tasks_output' in crew_output:
        st.subheader("Tasks Output")
        for i, task in enumerate(crew_output['tasks_output']):
            with st.expander(f"Task {i+1}: {task['description']}"):
                st.text_area("Output", task['raw'], height=200)

    # Display Terminal Output
    if 'terminal_output' in crew_output:
        st.subheader("Terminal Output")
        st.text_area("", crew_output['terminal_output'], height=400)

    # Display Full JSON
    st.subheader("Full CrewOutput JSON")
    st.json(json.dumps(crew_output, indent=2, default=str))
