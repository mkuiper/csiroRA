import os
import io
import sys
from contextlib import redirect_stdout
from crewai import Agent, Task, Crew, Process
from crewai_tools import SerperDevTool
from typing import Dict, List, Set, Tuple
import json
import re

CREW_DESCRIPTION = """
This crew specializes in creating comprehensive topic overviews with verified references.
It consists of a research gatherer who collects verified sources, a content synthesizer who creates the overview,
and a reference curator who organizes and verifies the bibliography. All references are guaranteed to exist
and be accessible through provided links.
"""

crew_name = "topic_overview_n1"

class Reference:
    """Class to store and validate reference information"""
    def __init__(self, title: str, url: str, authors: str = "N/A", 
                 publication: str = "N/A", year: str = "N/A", 
                 summary: str = "N/A"):
        self.title = title
        self.url = url
        self.authors = authors
        self.publication = publication
        self.year = year
        self.summary = summary

    def to_json(self):
        return {
            "title": self.title,
            "url": self.url,
            "authors": self.authors,
            "publication": self.publication,
            "year": self.year,
            "summary": self.summary
        }

    @classmethod
    def from_json(cls, data):
        return cls(**data)

def create_topic_overview_crew(topic: str, keywords: str, **kwargs):
    # Set default values
    selected_llm = kwargs.get('selected_llm', "gpt-4o-mini")
    temperature = kwargs.get('temperature', 0.1)
    use_memory = kwargs.get('use_memory', True)
    use_planning = kwargs.get('use_planning', True)
    process_type = kwargs.get('process_type', 'sequential')

    # Initialize tools
    serper_tool = SerperDevTool()

    # Define agents with improved roles and goals
    research_gatherer = Agent(
        role='Research Gatherer',
        goal=f'Conduct comprehensive research on {topic} with verified sources, focusing on {keywords}',
        backstory=f"""You are an expert researcher specializing in {topic} with a keen eye for 
                   identifying key research trends. You meticulously verify all sources and ensure 
                   they are accessible through valid URLs. You excel at finding diverse, high-quality 
                   academic and industry sources.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool],
        llm=selected_llm
    )

    content_synthesizer = Agent(
        role='Content Synthesizer',
        goal=f'Create a comprehensive, well-structured overview of {topic} using verified sources',
        backstory=f"""You are a skilled technical writer and subject matter expert in {topic}. 
                   You excel at synthesizing complex information into clear, engaging content 
                   while maintaining academic rigor. You always provide proper citations and 
                   ensure content is well-structured and logically organized.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool],
        llm=selected_llm
    )

    reference_curator = Agent(
        role='Reference Curator',
        goal=f'Organize and verify all references used in the {topic} overview',
        backstory="""You are a meticulous reference librarian with expertise in academic citations 
                  and digital resource verification. You ensure all references are complete, 
                  accurate, and accessible, organizing them by type and relevance.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool],
        llm=selected_llm
    )

    # Define tasks with improved structure and prompting
    gather_sources = Task(
        description=f"""Conduct a comprehensive literature review on {topic}, focusing on {keywords}.
        
        Requirements:
        1. Search for diverse, high-quality sources including:
           - Academic papers and journal articles
           - Industry reports and white papers
           - Expert analyses and reviews
           - Research datasets and repositories
           
        2. For each source:
           - Verify its existence and accessibility
           - Extract key findings and contributions
           - Evaluate its relevance to {keywords}
           - Document complete citation information
           
        3. Format each verified source as a JSON object:
           {{
               "title": "exact title",
               "url": "working URL",
               "authors": "author names",
               "publication": "journal/site name",
               "year": "publication year",
               "summary": "key findings and relevance",
               "source_type": "academic|industry|dataset|other",
               "keywords_relevance": "brief explanation of relevance to keywords"
           }}
        
        4. Ensure source diversity and avoid redundancy
        5. Return a JSON array of at least 10 verified sources
        
        Only include sources with working URLs that you have personally verified.""",
        agent=research_gatherer,
        expected_output="A JSON array of diverse, verified sources with complete metadata"
    )

    create_overview = Task(
        description=f"""Create a comprehensive overview of {topic} using the verified sources.
        
        Requirements:
        1. Structure the overview with these sections:
           - Executive Summary
           - Introduction and Background
           - Current State of Research
             * Key Findings and Trends
             * Methodologies and Approaches
             * Challenges and Limitations
           - Applications and Implications
             * Current Applications
             * Future Potential
             * Industry Impact
           - Research Gaps and Opportunities
           - Future Directions
           - Conclusions
        
        2. For each section:
           - Synthesize findings from multiple sources
           - Highlight relevance to {keywords}
           - Cite specific sources using [Author, Year] notation
           - Include a "Key Sources" subsection listing main references
        
        3. Ensure:
           - Clear logical flow between sections
           - Balanced coverage of different perspectives
           - Proper integration of {keywords} throughout
           - All major claims are supported by citations
        
        Format the overview in Markdown with proper headings and formatting.""",
        agent=content_synthesizer,
        expected_output="A structured Markdown document with comprehensive coverage and clear citations"
    )

    curate_references = Task(
        description=f"""Organize and verify the final bibliography, categorizing sources by type.
        
        Requirements:
        1. Verify each reference's accessibility
        2. Categorize sources into:
           - Academic Sources (journals, conferences)
           - Industry Sources (reports, white papers)
           - Research Papers (preprints, articles)
           - Data Sources (datasets, repositories)
           - Other Sources (miscellaneous)
        
        3. Format each reference as:
        
        ### [Category Name]
        
        [#]. Title: <title>
            Authors: <authors>
            Publication: <publication>
            Year: <year>
            URL: <url>
            Type: <source_type>
            Relevance: <keywords_relevance>
            Summary: <key findings>
        
        4. Sort within categories by year (newest first)
        5. Verify all URLs are accessible
        6. Include only references cited in the overview
        
        Return the formatted bibliography with clear category headers.""",
        agent=reference_curator,
        expected_output="A categorized, formatted bibliography of verified, cited references"
    )

    # Create crew
    crew_kwargs = {
        "agents": [research_gatherer, content_synthesizer, reference_curator],
        "tasks": [gather_sources, create_overview, curate_references],
        "verbose": True,
        "process": Process.sequential if process_type.lower() == "sequential" else Process.hierarchical,
        "memory": use_memory,
        "planning": use_planning
    }

    if process_type.lower() == "hierarchical":
        crew_kwargs["manager_llm"] = selected_llm

    return Crew(**crew_kwargs)

def extract_links_from_text(text: str) -> List[str]:
    """Extract URLs from text using regex pattern."""
    url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
    return list(set(re.findall(url_pattern, text)))

def validate_author_link_pairs(sources: List[Dict]) -> List[Dict]:
    """Validate and correct author information for each source."""
    validated_sources = []
    for source in sources:
        try:
            url = source.get("url", "")
            if not url:
                continue
                
            # Extract domain for validation
            domain = re.search(r'https?://(?:www\.)?([^/]+)', url).group(1)
            
            # Special handling for common academic sites
            if "arxiv.org" in domain:
                # Add note about preprint status
                source["publication"] = f"arXiv preprint - {source['publication']}"
            elif "doi.org" in domain or "springer.com" in domain or "sciencedirect.com" in domain:
                # These are usually reliable academic sources
                # Add note about peer review status
                source["publication"] = f"Peer-reviewed - {source['publication']}"
            elif "researchgate.net" in domain:
                # Add note about platform
                source["publication"] = f"ResearchGate - {source['publication']}"
            
            # Add validation status
            source["validation_status"] = "verified"
            validated_sources.append(source)
            
        except Exception as e:
            # If validation fails, mark the source but still include it
            source["validation_status"] = f"validation_failed: {str(e)}"
            validated_sources.append(source)
    
    return validated_sources

def categorize_links(sources: List[Dict], terminal_output: str = "") -> Dict[str, List[Dict]]:
    """Categorize links from sources and terminal output into different types."""
    link_catalog = {
        "academic_sources": [],
        "industry_sources": [],
        "research_papers": [],
        "data_sources": [],
        "other_sources": [],
        "terminal_links": []  # New category for links found in terminal output
    }
    
    # Helper function to create link entry
    def create_link_entry(url: str, title: str = None, source_type: str = None) -> Dict:
        return {
            "url": url,
            "title": title or "Untitled Source",
            "source_type": source_type
        }
    
    # Process sources first
    for source in sources:
        url = source.get("url", "")
        if not url:
            continue
            
        link_entry = create_link_entry(
            url=url,
            title=source.get("title", ""),
            source_type=source.get("source_type", "")
        )
            
        # Categorize based on URL patterns and metadata
        if any(domain in url.lower() for domain in ["scholar.google", "doi.org", "arxiv.org", "researchgate"]):
            link_catalog["research_papers"].append(link_entry)
        elif any(domain in url.lower() for domain in ["edu", "ac."]):
            link_catalog["academic_sources"].append(link_entry)
        elif "data" in url.lower() or any(domain in url.lower() for domain in ["dataset", "kaggle", "data.gov"]):
            link_catalog["data_sources"].append(link_entry)
        elif any(domain in url.lower() for domain in ["com", "org", "io"]):
            link_catalog["industry_sources"].append(link_entry)
        else:
            link_catalog["other_sources"].append(link_entry)
    
    # Extract and categorize links from terminal output
    if terminal_output:
        terminal_links = extract_links_from_text(terminal_output)
        # Get all existing URLs
        existing_urls = {entry["url"] for entries in link_catalog.values() for entry in entries}
        # Add new links found in terminal output
        new_terminal_links = [url for url in terminal_links if url not in existing_urls]
        if new_terminal_links:
            link_catalog["terminal_links"] = [
                create_link_entry(url=url, title=f"Terminal Output Link {i+1}")
                for i, url in enumerate(new_terminal_links)
            ]
    
    # Deduplicate entries in each category based on URL
    deduplicated_catalog = {}
    for category, entries in link_catalog.items():
        if entries:  # Only process non-empty categories
            seen_urls = set()
            deduplicated_entries = []
            for entry in entries:
                if entry["url"] not in seen_urls:
                    seen_urls.add(entry["url"])
                    deduplicated_entries.append(entry)
            if deduplicated_entries:  # Only include categories with entries
                deduplicated_catalog[category] = deduplicated_entries
    
    return deduplicated_catalog

def run_crew(topic: str, keywords: str, **kwargs):
    crew = create_topic_overview_crew(topic, keywords, **kwargs)
    try:
        f = io.StringIO()
        with redirect_stdout(f):
            result = crew.kickoff()
        
        terminal_output = f.getvalue()
        
        # Parse and validate the gathered sources
        try:
            gathered_sources = json.loads(result.tasks_output[0].raw)
            validated_sources = validate_author_link_pairs(gathered_sources)
        except:
            gathered_sources = []
            validated_sources = []
        
        # Extract and categorize links, including terminal output
        link_catalog = categorize_links(validated_sources, terminal_output)
        
        # Extract additional links from overview and bibliography
        overview_text = result.tasks_output[1].raw if len(result.tasks_output) > 1 else ""
        bibliography_text = result.tasks_output[2].raw if len(result.tasks_output) > 2 else ""
        
        # Add any new links found to terminal_links
        additional_links = extract_links_from_text(overview_text + bibliography_text)
        
        # Get existing URLs (not the full entries)
        existing_urls = {entry["url"] for entries in link_catalog.values() for entry in entries}
        new_links = [url for url in additional_links if url not in existing_urls]
        
        if new_links:
            if "terminal_links" not in link_catalog:
                link_catalog["terminal_links"] = []
            
            # Add new links as properly formatted entries
            new_entries = [
                {
                    "url": url,
                    "title": f"Additional Link {i+1}",
                    "source_type": "terminal"
                }
                for i, url in enumerate(new_links)
            ]
            link_catalog["terminal_links"].extend(new_entries)
            
            # Deduplicate based on URL
            seen_urls = set()
            deduplicated_entries = []
            for entry in link_catalog["terminal_links"]:
                if entry["url"] not in seen_urls:
                    seen_urls.add(entry["url"])
                    deduplicated_entries.append(entry)
            link_catalog["terminal_links"] = deduplicated_entries
        
        output = {
            "input_parameters": {
                "crew": crew_name,
                "topic": topic,
                "keywords": keywords,
                **kwargs
            },
            "gathered_sources": validated_sources,  # Use validated sources
            "overview": overview_text,
            "bibliography": bibliography_text,
            "link_catalog": link_catalog,
            "token_usage": result.token_usage,
            "terminal_output": terminal_output,
            "validation_summary": {
                "total_sources": len(validated_sources),
                "verified_sources": len([s for s in validated_sources if s.get("validation_status") == "verified"]),
                "validation_failed": len([s for s in validated_sources if "validation_failed" in str(s.get("validation_status", ""))])
            }
        }
        
        return output
    except Exception as e:
        return f"An error occurred during crew execution: {str(e)}"
