import io
from contextlib import redirect_stdout
from crewai import Agent, Task, Crew, Process
from crewai_tools import SerperDevTool, WebsiteSearchTool
from typing import Dict, List, Tuple
import json
import re
import requests
from urllib.parse import urlparse
import time

CREW_DESCRIPTION = """
This crew specializes in investigating disease mechanisms for specific research topics.
It consists of a Literature Review Agent, Pathway Analysis Agent, Gene Annotation Agent, and Mechanism Outline Agent.
These agents collaborate to provide comprehensive insights into the biological mechanisms underlying diseases.
The final outputs include a literature review, pathway analysis, gene annotations, and a structured outline of the disease mechanisms in a markdown format.
"""
crew_name = "disease_mechanism_investigation"

def create_disease_mechanism_investigation_crew(topic, keywords, **kwargs):
    # Set default values, but allow them to be overridden by kwargs
    selected_llm = kwargs.get('selected_llm', "gpt-4o-mini")
    temperature = kwargs.get('temperature', 0.1)  # Ensure temperature is obtained from kwargs
    use_memory = kwargs.get('use_memory', True)
    use_planning = kwargs.get('use_planning', True)
    process_type = kwargs.get('process_type', 'sequential')

    # Initialize tools
    serper_tool = SerperDevTool()
    website_search_tool = WebsiteSearchTool()

    # Define agents
    literature_review_agent = Agent(
        role='Literature Review Agent',
        goal=f'Conduct a comprehensive review of existing literature on the disease mechanism for {topic}',
        backstory=f"""You are an expert in literature mining and synthesis, skilled in identifying relevant studies and extracting key information. 
        Your task is to review literature on {topic}, focusing on {keywords}.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool, website_search_tool],
        llm=selected_llm
    )

    pathway_analysis_agent = Agent(
        role='Pathway Analysis Agent',
        goal=f'Analyze biological pathways and networks involved in the disease mechanism for {topic}',
        backstory=f"""You are a systems biologist with expertise in analyzing complex biological networks and identifying key pathways and interactions. 
        Your task is to analyze pathways related to {topic}, considering {keywords}.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool, website_search_tool],
        llm=selected_llm
    )

    gene_annotation_agent = Agent(
        role='Gene Annotation Agent',
        goal=f'Annotate genes and proteins involved in the disease mechanism for {topic}',
        backstory=f"""You are a bioinformatician skilled in navigating and extracting information from various biological databases. 
        Your task is to annotate genes and proteins related to {topic}, focusing on {keywords}.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool, website_search_tool],
        llm=selected_llm
    )

    mechanism_outline_agent = Agent(
        role='Mechanism Outline Agent',
        goal=f'Create a structured outline of the identified disease mechanisms for {topic}',
        backstory=f"""You are an expert in information organization and presentation, able to distill complex information into a structured and easily understandable format. 
        Your task is to create an outline of disease mechanisms for {topic}, emphasizing {keywords}.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool, website_search_tool],
        llm=selected_llm
    )

    # Define tasks
    literature_review_task = Task(
        description=f"""Conduct a comprehensive review of existing literature on the disease mechanism for {topic}. Use the keywords: {keywords}.""",
        agent=literature_review_agent,
        expected_output=f"""
# Literature Review for {topic}

## Overview
This document presents a comprehensive literature review on the disease mechanism for {topic}, focusing on {keywords}.

## Key Studies
| Title | Authors | Journal | Year | DOI | Key Findings |
|-------|---------|---------|------|-----|--------------|
| Example Study | Author et al. | Journal of Disease Research | 2023 | [DOI](https://doi.org/...) | Brief summary of findings |

## Major Themes
1. Theme 1: [Description and relevance to {topic} and {keywords}]
2. Theme 2: [Description and relevance to {topic} and {keywords}]

## Gaps in Current Knowledge
[Identify areas where further research is needed]

## Summary of Findings
[Provide a brief summary of the key findings from the literature review, emphasizing aspects related to {keywords}]
        """
    )

    pathway_analysis_task = Task(
        description=f"""Analyze biological pathways and networks involved in the disease mechanism for {topic}. Identify critical pathways, interactions, and regulatory mechanisms.""",
        agent=pathway_analysis_agent,
        expected_output=f"""
# Pathway Analysis for {topic}

## Overview
This document presents the analysis of biological pathways and networks involved in the disease mechanism for {topic}, with a focus on {keywords}.

## Key Pathways
1. Pathway 1: [Description and relevance to {topic} and {keywords}]
2. Pathway 2: [Description and relevance to {topic} and {keywords}]

## Critical Interactions
| Interaction | Involved Molecules | Relevance to {topic} |
|-------------|--------------------|-----------------------|
| Interaction 1 | Molecule A, Molecule B | Brief description of relevance |

## Regulatory Mechanisms
[Describe key regulatory mechanisms identified]

## Pathway Diagram
[Provide a description or placeholder for a pathway diagram]

## Implications for Disease Mechanism
[Discuss how the identified pathways and interactions contribute to the disease mechanism of {topic}]
        """
    )

    gene_annotation_task = Task(
        description=f"""Annotate genes and proteins involved in the disease mechanism for {topic}. Provide detailed information on their functions, interactions, and links to the disease.""",
        agent=gene_annotation_agent,
        expected_output=f"""
# Gene and Protein Annotation for {topic}

## Overview
This document provides annotations for genes and proteins involved in the disease mechanism for {topic}, with emphasis on {keywords}.

## Key Genes and Proteins
| Gene/Protein | Function | Interactions | Link to {topic} | Database Reference |
|--------------|----------|--------------|-----------------|---------------------|
| Gene A | Brief functional description | Interacts with X, Y, Z | Role in disease mechanism | [UniProt](https://www.uniprot.org/...) |

## Genetic Variants
[List and describe any relevant genetic variants associated with {topic}]

## Protein Structures
[Provide information on relevant protein structures, if available]

## Functional Pathways
[Describe how the annotated genes and proteins fit into functional pathways relevant to {topic}]

## Potential Therapeutic Targets
[Identify genes or proteins that could be potential therapeutic targets for {topic}]
        """
    )

    mechanism_outline_task = Task(
        description=f"""Create a structured outline of the identified disease mechanisms for {topic}. Organize key findings, pathways, and gene information into a clear and concise format.""",
        agent=mechanism_outline_agent,
        expected_output=f"""
# Disease Mechanism Outline for {topic}

## I. Introduction
   A. Brief overview of {topic}
   B. Relevance of {keywords}

## II. Key Molecular Players
   A. Genes
      1. Gene A
      2. Gene B
   B. Proteins
      1. Protein X
      2. Protein Y

## III. Critical Pathways
   A. Pathway 1
      1. Key components
      2. Regulatory mechanisms
   B. Pathway 2
      1. Key components
      2. Regulatory mechanisms

## IV. Disease Progression
   A. Initial trigger
   B. Cascade of events
   C. Cellular and tissue effects

## V. Genetic and Environmental Factors
   A. Genetic predisposition
   B. Environmental influences

## VI. Potential Intervention Points
   A. Therapeutic targets
   B. Preventive strategies

## VII. Future Research Directions
   A. Knowledge gaps
   B. Emerging technologies for study

## VIII. Conclusion
   A. Summary of key mechanisms
   B. Implications for treatment and prevention
        """
    )

    # Create the crew
    crew_kwargs = {
        "agents": [literature_review_agent, pathway_analysis_agent, gene_annotation_agent, mechanism_outline_agent],
        "tasks": [literature_review_task, pathway_analysis_task, gene_annotation_task, mechanism_outline_task],
        "verbose": True,
        "process": Process.sequential if process_type.lower() == "sequential" else Process.hierarchical,
        "memory": use_memory,
        "planning": use_planning
    }


    # Add manager_llm and its temperature for hierarchical process
    if process_type.lower() == "hierarchical":
        manager_llm = kwargs.get('manager_llm', selected_llm)
        manager_temperature = kwargs.get('manager_temperature', temperature)

        # Simply pass the manager_llm and its temperature
        crew_kwargs["manager_llm"] = manager_llm

    crew = Crew(**crew_kwargs)

    return crew

def extract_links_from_text(text: str) -> List[str]:
    """Extract URLs from text using regex pattern."""
    url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
    return list(set(re.findall(url_pattern, text)))

def validate_scientific_source(url: str, timeout: int = 10) -> Tuple[bool, str, Dict]:
    """Validate a scientific source URL and extract metadata."""
    try:
        # Check if URL is properly formatted
        parsed_url = urlparse(url)
        if not all([parsed_url.scheme, parsed_url.netloc]):
            return False, "Invalid URL format", {}

        # Attempt to access the URL
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        response = requests.head(url, headers=headers, timeout=timeout, allow_redirects=True)
        
        # Check response
        if response.status_code != 200:
            return False, f"URL not accessible (Status: {response.status_code})", {}

        # Extract and validate metadata
        metadata = {}
        
        # Check for DOI
        if "doi.org" in url:
            doi = url.split("doi.org/")[-1]
            metadata["doi"] = doi
            # Could add DOI validation here
        
        # Validate based on source type
        domain = parsed_url.netloc.lower()
        
        # PubMed validation
        if "pubmed" in domain or "ncbi.nlm.nih.gov" in domain:
            metadata["source_type"] = "pubmed"
            metadata["validated_type"] = "primary_literature"
            
        # Database validations
        elif any(db in domain for db in ["uniprot.org", "ensembl.org", "genecards.org"]):
            metadata["source_type"] = "database"
            metadata["validated_type"] = "biological_database"
            
        # Journal validations
        elif any(journal in domain for journal in ["nature.com", "science.org", "cell.com"]):
            metadata["source_type"] = "journal"
            metadata["validated_type"] = "primary_literature"
            
        # Add timestamp of validation
        metadata["validated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        
        return True, "Validation successful", metadata

    except requests.Timeout:
        return False, "Timeout while accessing URL", {}
    except requests.RequestException as e:
        return False, f"Error accessing URL: {str(e)}", {}
    except Exception as e:
        return False, f"Validation error: {str(e)}", {}

def validate_source_batch(sources: List[Dict]) -> List[Dict]:
    """Validate a batch of sources and update their metadata."""
    validated_sources = []
    
    for source in sources:
        url = source.get("url", "")
        if not url:
            source["validation_status"] = {"valid": False, "reason": "No URL provided"}
            validated_sources.append(source)
            continue
            
        # Validate the source
        is_valid, reason, metadata = validate_scientific_source(url)
        
        # Update source with validation info
        source["validation_status"] = {
            "valid": is_valid,
            "reason": reason,
            "validated_at": metadata.get("validated_at", ""),
            "metadata": metadata
        }
        
        validated_sources.append(source)
    
    return validated_sources

def create_link_entry(url: str, title: str = None, source_type: str = None, bio_info: Dict = None) -> Dict:
    """Create a standardized link entry with validation."""
    entry = {
        "url": url,
        "title": title or "Untitled Source",
        "source_type": source_type or "unknown"
    }
    
    # Validate the source immediately
    is_valid, reason, metadata = validate_scientific_source(url)
    entry["validation_status"] = {
        "valid": is_valid,
        "reason": reason,
        "validated_at": metadata.get("validated_at", ""),
        "metadata": metadata
    }
    
    if bio_info:
        entry.update(bio_info)
    
    return entry

def categorize_biological_links(text: str, terminal_output: str = "") -> Dict[str, List[Dict]]:
    """Categorize and validate links from biological research results."""
    link_catalog = {
        "pubmed_articles": [],      # PubMed and scientific articles
        "gene_databases": [],       # Gene databases (NCBI, Ensembl, GeneCards)
        "protein_databases": [],    # Protein databases (UniProt, PDB, SwissProt)
        "pathway_databases": [],    # Pathway databases (KEGG, Reactome, BioCyc)
        "disease_databases": [],    # Disease databases (OMIM, DisGeNET, MalaCards)
        "genome_browsers": [],      # Genome browsers (UCSC, Ensembl)
        "other_sources": [],        # Other biological resources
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
        if any(db in url_lower for db in ["pubmed", "ncbi.nlm.nih.gov/pubmed", "doi.org"]):
            entry["source_type"] = "publication"
            link_catalog["pubmed_articles"].append(entry)
        
        elif any(db in url_lower for db in ["ncbi.nlm.nih.gov/gene", "ensembl.org", "genecards.org"]):
            entry["source_type"] = "gene_database"
            link_catalog["gene_databases"].append(entry)
        
        elif any(db in url_lower for db in ["uniprot.org", "rcsb.org", "pdb.org", "expasy.org"]):
            entry["source_type"] = "protein_database"
            link_catalog["protein_databases"].append(entry)
        
        elif any(db in url_lower for db in ["genome.ucsc.edu", "ensemblgenomes.org"]):
            entry["source_type"] = "genome_browser"
            link_catalog["genome_browsers"].append(entry)
        
        elif any(db in url_lower for db in ["kegg.jp", "reactome.org", "biocyc.org", "wikipathways.org"]):
            entry["source_type"] = "pathway_database"
            link_catalog["pathway_databases"].append(entry)
        
        elif any(db in url_lower for db in ["omim.org", "disgenet.org", "malacards.org"]):
            entry["source_type"] = "disease_database"
            link_catalog["disease_databases"].append(entry)
        
        else:
            entry["source_type"] = "other"
            link_catalog["other_sources"].append(entry)
    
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
    
    # Validate all entries in the catalog
    validated_catalog = {}
    for category, entries in deduplicated_catalog.items():
        if entries:
            validated_entries = validate_source_batch(entries)
            # Only include entries that passed validation
            valid_entries = [entry for entry in validated_entries if entry["validation_status"]["valid"]]
            if valid_entries:
                validated_catalog[category] = valid_entries
    
    return validated_catalog

def run_crew(topic, keywords, **kwargs):
    crew = create_disease_mechanism_investigation_crew(topic, keywords, **kwargs)
    try:
        f = io.StringIO()
        with redirect_stdout(f):
            result = crew.kickoff()
        
        terminal_output = f.getvalue()
        
        # Extract and categorize links from all sources
        all_text = "\n".join([
            task_output.raw for task_output in result.tasks_output
        ])
        link_catalog = categorize_biological_links(all_text, terminal_output)
        
        # Calculate validation statistics
        validation_stats = {
            "total_sources": sum(len(sources) for sources in link_catalog.values()),
            "valid_sources": sum(
                len([s for s in sources if s["validation_status"]["valid"]])
                for sources in link_catalog.values()
            ),
            "invalid_sources": sum(
                len([s for s in sources if not s["validation_status"]["valid"]])
                for sources in link_catalog.values()
            ),
            "validation_summary": {
                category: {
                    "total": len(sources),
                    "valid": len([s for s in sources if s["validation_status"]["valid"]]),
                    "invalid": len([s for s in sources if not s["validation_status"]["valid"]])
                }
                for category, sources in link_catalog.items()
            }
        }
        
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
            "validation_stats": validation_stats,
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
