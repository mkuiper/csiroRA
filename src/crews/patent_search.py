import os
import io
from contextlib import redirect_stdout
from crewai import Agent, Task, Crew, Process
from crewai_tools import SerperDevTool
from typing import Dict, List
import json
import re

CREW_DESCRIPTION = """
This crew specializes in conducting comprehensive patent searches and analyses.
It consists of a patent searcher, a patent analyst, and a report writer who collaborate to identify, analyze, and document relevant patents and opportunities related to a given research topic.
The final outputs are provided as structured data and a comprehensive report for easy integration into research projects or decision-making processes.
"""
crew_name = "patent_search"

def create_patent_search_crew(topic, keywords, **kwargs):
    # Set default values, but allow them to be overridden by kwargs
    selected_llm = kwargs.get('selected_llm', "gpt-4o-mini")
    temperature = kwargs.get('temperature', 0.1)
    use_memory = kwargs.get('use_memory', True)
    use_planning = kwargs.get('use_planning', True)
    process_type = kwargs.get('process_type', 'sequential')

    # Initialize tools
    serper_tool = SerperDevTool()

    # Define agents
    patent_searcher = Agent(
        role='Patent Searcher',
        goal=f'Conduct a comprehensive patent search on {topic}, focusing on keywords: {keywords}',
        backstory=f"""You are an expert patent searcher with extensive experience in identifying relevant patents 
                   and prior art across various technological domains. You are skilled at using patent databases 
                   like USPTO, EPO, WIPO, and Google Patents. You always provide direct links to patent documents 
                   and maintain clear records of all patent sources.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool],
        llm=selected_llm
    )

    patent_analyst = Agent(
        role='Patent Analyst',
        goal=f'Analyze identified patents related to {topic}, evaluate protection levels, and identify innovation opportunities',
        backstory=f"""You are a skilled patent analyst with a deep understanding of patent landscapes and innovation trends.
                   You excel at analyzing patent families, identifying prior art relationships, and evaluating legal status.
                   You always provide links to supporting documentation and analysis sources.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool],
        llm=selected_llm
    )

    report_writer = Agent(
        role='Report Writer',
        goal=f'Compile a comprehensive report on patent search findings, protection levels, and opportunities related to {topic}',
        backstory=f"""You are an experienced technical writer specializing in patent reports and technology landscapes.
                   You excel at organizing patent information with clear citations and links to source documents.
                   You ensure all referenced patents include proper links to their database entries.""",
        verbose=True,
        allow_delegation=False,
        llm=selected_llm
    )

    # Define tasks
    conduct_patent_search = Task(
        description=f"""Perform a comprehensive patent search on {topic}, with a focus on {keywords}. Your task includes:
        1. Identifying relevant patents and patent applications from diverse databases:
           - Search USPTO, EPO, WIPO, and Google Patents
           - Provide direct links to patent database entries
           - Include links to full-text patent documents where available
        
        2. For each relevant patent found:
           - Provide the patent/application number and direct database link
           - Include a link to the full patent document (PDF if available)
           - Note any related patent family information with links
           
        3. Document prior art:
           - Identify and link to relevant prior art documents
           - Include links to cited patents and references
           
        4. Format your findings as a structured list with clear sections for:
           - Primary patent documents (with database links)
           - Related patent families
           - Prior art references
           - Additional relevant sources
        
        Return your findings as a structured summary with all relevant links included.""",
        agent=patent_searcher,
        expected_output="A structured summary of patent search findings with database links and document references."
    )

    analyze_patent_landscape = Task(
        description=f"""Analyze the patent landscape for {topic} based on the patent search findings. Your task includes:
        1. Evaluate protection levels:
           - Analyze patent claims and scope
           - Include links to legal status information
           - Reference specific patent documents using direct links
        
        2. Identify innovation opportunities:
           - Map patent white spaces
           - Link to supporting analysis documents
           - Reference landscape visualization tools
        
        3. Assess competitive landscape:
           - Link to assignee/company patent portfolios
           - Include relevant industry analysis reports
           - Provide links to patent family information
        
        4. Analyze filing trends:
           - Link to patent statistics and visualizations
           - Include links to trend analysis tools
           - Reference supporting market reports
        
        Return your analysis as a structured document with links to all supporting sources.""",
        agent=patent_analyst,
        expected_output="A structured analysis of the patent landscape with links to supporting documentation."
    )

    write_comprehensive_report = Task(
        description=f"""Create a comprehensive report summarizing the patent search and analysis for {topic}. Your task includes:
        1. Executive Summary:
           - Overview of key findings
           - Links to most significant patents
           - Summary of innovation opportunities
        
        2. Detailed Findings:
           - Patent search results with database links
           - Landscape analysis with supporting documentation
           - Prior art summary with reference links
        
        3. Patent Documentation:
           - Links to all referenced patent documents
           - Patent family information with links
           - Legal status information with source links
        
        4. Recommendations:
           - Innovation opportunities with supporting analysis
           - Strategic considerations with reference documents
           - Next steps with relevant resources
        
        Format the report in Markdown with proper sections and ensure all patents and sources are properly linked.""",
        agent=report_writer,
        expected_output="A comprehensive report with proper citation links and source documentation."
    )

    # Create your crew
    crew_kwargs = {
        "agents": [patent_searcher, patent_analyst, report_writer],
        "tasks": [conduct_patent_search, analyze_patent_landscape, write_comprehensive_report],
        "verbose": True,
        "process": Process.sequential if process_type.lower() == "sequential" else Process.hierarchical,
        "memory": use_memory,
        "planning": use_planning
    }

    if process_type.lower() == "hierarchical":
        manager_llm = kwargs.get('manager_llm', selected_llm)
        manager_temperature = kwargs.get('manager_temperature', temperature)
        crew_kwargs["manager_llm"] = manager_llm

    crew = Crew(**crew_kwargs)
    return crew

def extract_links_from_text(text: str) -> List[str]:
    """Extract URLs from text using regex pattern."""
    url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
    return list(set(re.findall(url_pattern, text)))

def create_link_entry(url: str, title: str = None, source_type: str = None, patent_info: Dict = None) -> Dict:
    """Create a standardized link entry with optional patent information."""
    entry = {
        "url": url,
        "title": title or "Untitled Patent",
        "source_type": source_type or "unknown"
    }
    if patent_info:
        entry.update(patent_info)
    return entry

def categorize_patent_links(text: str, terminal_output: str = "") -> Dict[str, List[Dict]]:
    """Categorize links from patent search results and terminal output."""
    link_catalog = {
        "patent_databases": [],      # Links to patent database entries (USPTO, EPO, WIPO, etc.)
        "patent_documents": [],      # Direct links to patent documents/PDFs
        "patent_families": [],       # Links to patent family information
        "prior_art": [],            # Links to prior art references
        "analysis_sources": [],      # Links to patent analysis or reports
        "legal_status": [],         # Links to legal status information
        "terminal_links": []        # Additional links found in terminal output
    }
    
    # Extract all links from the text
    links = extract_links_from_text(text)
    
    # Categorize links based on URL patterns
    for url in links:
        url_lower = url.lower()
        
        # Create basic link entry
        entry = create_link_entry(url=url)
        
        # Categorize based on URL patterns
        if any(db in url_lower for db in ["uspto.gov", "epo.org", "wipo.int", "google.com/patents"]):
            entry["source_type"] = "patent_database"
            link_catalog["patent_databases"].append(entry)
        
        elif any(ext in url_lower for ext in [".pdf", "/pdf", "full-text"]):
            entry["source_type"] = "patent_document"
            link_catalog["patent_documents"].append(entry)
        
        elif any(term in url_lower for term in ["family", "inpadoc", "espacenet"]):
            entry["source_type"] = "patent_family"
            link_catalog["patent_families"].append(entry)
        
        elif any(term in url_lower for term in ["prior-art", "citation", "reference"]):
            entry["source_type"] = "prior_art"
            link_catalog["prior_art"].append(entry)
        
        elif any(term in url_lower for term in ["analysis", "report", "landscape"]):
            entry["source_type"] = "analysis"
            link_catalog["analysis_sources"].append(entry)
        
        elif any(term in url_lower for term in ["legal", "status", "litigation"]):
            entry["source_type"] = "legal_status"
            link_catalog["legal_status"].append(entry)
    
    # Process terminal output if provided
    if terminal_output:
        terminal_links = extract_links_from_text(terminal_output)
        # Get existing URLs
        existing_urls = {entry["url"] for entries in link_catalog.values() for entry in entries}
        # Add new links found in terminal output
        new_links = [url for url in terminal_links if url not in existing_urls]
        if new_links:
            link_catalog["terminal_links"].extend([
                create_link_entry(
                    url=url,
                    title=f"Terminal Output Link {i+1}",
                    source_type="terminal"
                )
                for i, url in enumerate(new_links)
            ])
    
    # Deduplicate entries in each category
    deduplicated_catalog = {}
    for category, entries in link_catalog.items():
        if entries:
            seen_urls = set()
            deduplicated_entries = []
            for entry in entries:
                if entry["url"] not in seen_urls:
                    seen_urls.add(entry["url"])
                    deduplicated_entries.append(entry)
            if deduplicated_entries:
                deduplicated_catalog[category] = deduplicated_entries
    
    return deduplicated_catalog

def run_crew(topic, keywords, **kwargs):
    crew = create_patent_search_crew(topic, keywords, **kwargs)
    try:
        f = io.StringIO()
        with redirect_stdout(f):
            result = crew.kickoff()
        
        terminal_output = f.getvalue()
        
        # Extract and categorize links from all sources
        all_text = "\n".join([
            task_output.raw for task_output in result.tasks_output
        ])
        link_catalog = categorize_patent_links(all_text, terminal_output)
        
        output = {
            "input_parameters": {
                "crew": crew_name,
                "topic": topic,
                "keywords": keywords,
                **kwargs
            },
            "token_usage": result.token_usage,
            "tasks_output": [],
            "raw_output": result.raw,
            "link_catalog": link_catalog,
            "terminal_output": terminal_output
        }
        
        for task_output in result.tasks_output:
            output["tasks_output"].append({
                "description": task_output.description,
                "raw": task_output.raw
            })
        
        return output
    except Exception as e:
        return f"An error occurred during crew execution: {str(e)}"
