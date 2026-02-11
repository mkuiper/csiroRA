import os
import io
import sys
from contextlib import redirect_stdout
from crewai import Agent, Task, Crew, Process
from crewai_tools import SerperDevTool
try:
    from .tools.uniprot_tool import UniProtTool
except ImportError:
    from tools.uniprot_tool import UniProtTool
from typing import Dict, List, Tuple
import re
from urllib.parse import urlparse
import requests
import time

CREW_DESCRIPTION = """
This crew specializes in analyzing potential functional relationships between genes identified in genome association studies.
It employs a chain-of-thought approach to generate and evaluate hypotheses about gene associations, using protein
function data, pathway information, and literature evidence to assess the plausibility of connections.
"""

crew_name = "gene_association_analysis"

def extract_links_from_text(text: str) -> List[str]:
    """Extract URLs from text using regex pattern."""
    url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
    return list(set(re.findall(url_pattern, text)))

def validate_scientific_source(url: str, timeout: int = 10) -> Tuple[bool, str, Dict]:
    """Validate a scientific source URL and extract metadata."""
    try:
        parsed_url = urlparse(url)
        if not all([parsed_url.scheme, parsed_url.netloc]):
            return False, "Invalid URL format", {}

        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        response = requests.head(url, headers=headers, timeout=timeout, allow_redirects=True)
        
        if response.status_code != 200:
            return False, f"URL not accessible (Status: {response.status_code})", {}

        metadata = {
            "validated_at": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        
        # Categorize the source
        domain = parsed_url.netloc.lower()
        if "uniprot.org" in domain:
            metadata["source_type"] = "protein_database"
            metadata["database"] = "UniProt"
        elif any(db in domain for db in ["ncbi.nlm.nih.gov", "pubmed"]):
            metadata["source_type"] = "literature"
            metadata["database"] = "PubMed/NCBI"
        elif "doi.org" in url:
            metadata["source_type"] = "publication"
            metadata["doi"] = url.split("doi.org/")[-1]
        
        return True, "Validation successful", metadata

    except Exception as e:
        return False, f"Validation error: {str(e)}", {}

def categorize_gene_related_links(text: str, terminal_output: str = "") -> Dict[str, List[Dict]]:
    """Categorize and validate links from gene association research."""
    link_catalog = {
        "protein_databases": [],    # UniProt, PDB, etc.
        "gene_databases": [],       # NCBI Gene, Ensembl, etc.
        "publications": [],         # DOIs and PubMed links
        "pathway_databases": [],    # KEGG, Reactome, etc.
        "other_sources": [],
        "terminal_links": []
    }
    
    # Extract and process links from both main text and terminal output
    all_text = f"{text}\n{terminal_output}"
    links = extract_links_from_text(all_text)
    
    for url in links:
        url_lower = url.lower()
        is_valid, reason, metadata = validate_scientific_source(url)
        
        entry = {
            "url": url,
            "validation_status": {
                "valid": is_valid,
                "reason": reason,
                "metadata": metadata
            }
        }
        
        # Categorize the link
        if "uniprot.org" in url_lower:
            link_catalog["protein_databases"].append(entry)
        elif any(db in url_lower for db in ["ncbi.nlm.nih.gov/gene", "ensembl.org"]):
            link_catalog["gene_databases"].append(entry)
        elif any(db in url_lower for db in ["pubmed", "doi.org"]):
            link_catalog["publications"].append(entry)
        elif any(db in url_lower for db in ["kegg.jp", "reactome.org"]):
            link_catalog["pathway_databases"].append(entry)
        else:
            link_catalog["other_sources"].append(entry)
    
    return link_catalog

def create_gene_association_crew(topic, keywords, **kwargs):
    # Set default values, but allow them to be overridden by kwargs
    selected_llm = kwargs.get('selected_llm', "gpt-4")
    use_memory = kwargs.get('use_memory', True)
    use_planning = kwargs.get('use_planning', True)
    process_type = kwargs.get('process_type', 'sequential')

    # Initialize tools
    serper_tool = SerperDevTool()
    uniprot_tool = UniProtTool()

    gene_function_analyst = Agent(
        role='Gene Function Analyst',
        goal=f'Analyze individual gene functions and characteristics for {topic}',
        backstory="""You are an expert in molecular biology and gene function analysis. 
                  You excel at interpreting protein functions, domains, and gene expression patterns.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool, uniprot_tool],
        llm=selected_llm
    )

    connection_analyzer = Agent(
        role='Connection Pattern Analyzer',
        goal=f'Identify obvious connections and clear non-associations between genes in {topic}',
        backstory="""You are a systems biologist specialized in analyzing gene and protein relationships. 
                  You excel at identifying both clear connections (shared pathways, known interactions) 
                  and recognizing when genes are likely unrelated (different cellular locations, 
                  non-overlapping functions).""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool, uniprot_tool],
        llm=selected_llm
    )

    hypothesis_generator = Agent(
        role='Association Hypothesis Generator',
        goal=f'Generate and refine hypotheses about potential gene associations for {topic}',
        backstory="""You are a creative and analytical scientist specialized in developing 
                  testable hypotheses about gene associations. You excel at identifying potential 
                  molecular and functional connections between genes.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool],
        llm=selected_llm
    )

    evidence_evaluator = Agent(
        role='Evidence Evaluator',
        goal=f'Evaluate evidence for gene associations in {topic}',
        backstory="""You are a rigorous scientist specialized in evaluating biological evidence. 
                  You excel at assessing the strength of scientific evidence and determining the 
                  plausibility of proposed gene associations.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool],
        llm=selected_llm
    )

    analyze_genes = Task(
        description=f"""Analyze the functions and characteristics of genes related to {topic}, focusing on {keywords}. 
        Use the UniProtTool to gather detailed information about each gene. 
        
        Format your response in markdown:
        
        # Gene Analysis Report
        
        ## Individual Gene Profiles
        
        | Gene | UniProt ID | Primary Function | Pathways | Cellular Location |
        |------|------------|------------------|----------|-------------------|
        | Gene1 | PXXXXX | Function description | Pathway1, Pathway2 | Location |
        
        ## Detailed Annotations
        
        ### [Gene Name] (UniProt: [ID])
        - **Key Functions**: 
        - **Pathways**: 
        - **Domains**: 
        - **GO Terms**: 
        """,
        agent=gene_function_analyst,
        expected_output="Markdown formatted gene analysis report with tables and annotations"
    )

    analyze_connections = Task(
        description=f"""Analyze the gene profiles to identify both obvious connections and likely unrelated genes for {topic}.
        Use pathway data, cellular locations, and functional annotations to make these determinations.
        IMPORTANT: All connections must include links to supporting evidence (UniProt, PubMed, or other databases).
        
        Format your response in markdown:
        
        # Gene Connection Analysis
        
        ## Obvious Connections
        
        | Gene Pair | Connection Type | Evidence | Supporting Links | Confidence |
        |-----------|----------------|----------|------------------|------------|
        | GeneA-GeneB | Direct Interaction | Same pathway, protein complex | [UniProt](link), [PubMed](link) | High |
        
        ### Details of Clear Associations
        1. **[GeneA]-[GeneB] Connection**
           - **Type**: [e.g., Physical Interaction, Same Pathway]
           - **Evidence**: [Specific details]
           - **Supporting References**:
             * UniProt Entry: [Link to specific UniProt entry]
             * Literature: [PubMed/DOI links to relevant papers]
             * Pathway DB: [Link to pathway database entry]
           - **Evidence Quality**: [Assessment of evidence quality]
        """,
        agent=connection_analyzer,
        expected_output="Markdown formatted analysis with verified references"
    )

    generate_hypotheses = Task(
        description=f"""Based on the gene analysis, generate hypotheses about potential associations between the genes in {topic}.
        Consider molecular mechanisms, pathway interactions, and functional relationships.
        IMPORTANT: Each hypothesis must be supported by specific references with links to databases or literature.
        
        Format your response in markdown:
        
        # Association Hypotheses
        
        ## Interaction Matrix
        
        | Gene A | Gene B | Interaction Score | Evidence Links | Confidence |
        |--------|--------|------------------|----------------|------------|
        | Gene1 | Gene2 | High/Medium/Low | [UniProt](link), [PubMed](link) | 0.8 |
        
        ## Detailed Hypotheses
        
        ### Hypothesis 1: [Title]
        - **Genes Involved**: [Gene A], [Gene B]
        - **Type of Interaction**: [e.g., Physical, Regulatory, Pathway]
        - **Proposed Mechanism**: 
        - **Supporting Evidence**:
          * Direct Evidence:
            - [Database Entry](link): Description of relevant information
            - [Research Paper](DOI/PubMed link): Key findings
          * Indirect Evidence:
            - [Pathway Database](link): Related pathway information
            - [Gene Expression Data](link): Correlation evidence
        - **Confidence Score**: [0-1]
        - **Evidence Quality Assessment**: Brief evaluation of evidence strength
        """,
        agent=hypothesis_generator,
        expected_output="Markdown formatted hypotheses with verified references"
    )

    evaluate_evidence = Task(
        description=f"""Evaluate the evidence for each hypothesis about gene associations in {topic}.
        Create a comprehensive analysis of the strength and reliability of each proposed interaction.
        IMPORTANT: All evaluations must reference specific sources with links to databases or literature.
        
        Format your response in markdown:
        
        # Evidence Evaluation Report
        
        ## Summary Matrix
        
        | Hypothesis | Evidence Strength | Supporting Links | Overall Score |
        |------------|-------------------|------------------|---------------|
        | H1: GeneA-GeneB | Strong/Medium/Weak | [UniProt](link), [PubMed](link) | 0.85 |
        
        ## Detailed Evaluation
        
        ### Hypothesis 1
        - **Evidence Sources**:
          * Primary Sources:
            - [Research Paper](DOI/PubMed link): Key findings and relevance
            - [Database Entry](link): Specific supporting data
          * Secondary Sources:
            - [Review Article](DOI/PubMed link): Context and analysis
            - [Pathway Database](link): Related interactions
        - **Evidence Quality Assessment**:
          * Experimental Evidence: [Links to relevant methodology papers]
          * Computational Predictions: [Links to tools/databases used]
          * Reproducibility: [Links to replication studies if available]
        - **Gaps and Uncertainties**: 
          * [Link to contradicting studies if any]
          * [Links to methodology limitations]
        
        ## Research Recommendations
        1. [Specific experiment with reference to similar successful approaches]
        2. [Data needed with links to relevant databases or repositories]
        """,
        agent=evidence_evaluator,
        expected_output="Markdown formatted evidence evaluation with verified references"
    )

    # Create your crew
    crew_kwargs = {
        "agents": [gene_function_analyst, hypothesis_generator, evidence_evaluator],
        "tasks": [analyze_genes, generate_hypotheses, evaluate_evidence],
        "verbose": True,
        "process": Process.sequential if process_type.lower() == "sequential" else Process.hierarchical,
        "memory": use_memory,
        "planning": use_planning
    }

    # Add manager_llm for hierarchical process
    if process_type.lower() == "hierarchical":
        crew_kwargs["manager_llm"] = selected_llm

    crew = Crew(**crew_kwargs)
    return crew

def run_crew(topic, keywords, **kwargs):
    crew = create_gene_association_crew(topic, keywords, **kwargs)
    try:
        f = io.StringIO()
        with redirect_stdout(f):
            result = crew.kickoff()
        
        terminal_output = f.getvalue()
        
        # Extract and categorize links from all sources
        all_text = "\n".join([
            task_output.raw for task_output in result.tasks_output
        ])
        link_catalog = categorize_gene_related_links(all_text, terminal_output)
        
        # Calculate validation statistics
        validation_stats = {
            "total_sources": sum(len(sources) for sources in link_catalog.values()),
            "valid_sources": sum(
                len([s for s in sources if s["validation_status"]["valid"]])
                for sources in link_catalog.values()
            ),
            "by_category": {
                category: {
                    "total": len(sources),
                    "valid": len([s for s in sources if s["validation_status"]["valid"]])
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
            "terminal_output": terminal_output,
            "llm_details": {
                "model": kwargs.get("selected_llm", "default"),
                "temperature": kwargs.get("temperature", 0.2)
            }
        }
        
        for task_output in result.tasks_output:
            output["tasks_output"].append({
                "description": task_output.description,
                "raw": task_output.raw
            })
        
        return output
    except Exception as e:
        return f"An error occurred during crew execution: {str(e)}"