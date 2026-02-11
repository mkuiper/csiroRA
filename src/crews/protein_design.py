import io
from contextlib import redirect_stdout
from crewai import Agent, Task, Crew, Process
from crewai_tools import SerperDevTool, WebsiteSearchTool

CREW_DESCRIPTION = """
This crew specializes in basic protein analysis and design for specific research topics.
It consists of a Literature Search Agent, a Sequence Analysis Agent, and a Structure Prediction Agent.
These agents collaborate to provide insights into protein structure and function.
The final outputs include a literature review, sequence analysis, and structural predictions in a markdown format.
"""
crew_name = "protein_design"

def create_protein_design_crew(topic, keywords, **kwargs):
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
    search_agent = Agent(
        role='Literature Search Agent',
        goal=f'Conduct a comprehensive literature search on the protein: {topic}',
        backstory=f"You are a skilled literature search agent specializing in protein science. Your task is to find relevant papers, sequences, and structures for {topic}, focusing on {keywords}.",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool, website_search_tool],
        llm=selected_llm
    )

    sequence_analysis_agent = Agent(
        role='Sequence Analysis Agent',
        goal=f'Analyze the sequences of {topic} and its homologs',
        backstory=f"You are an expert in protein sequence analysis. Your role is to identify functionally important regions and residues in the sequences of {topic} and its homologs, with emphasis on {keywords}.",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool, website_search_tool],
        llm=selected_llm
    )

    structure_prediction_agent = Agent(
        role='Structure Prediction Agent',
        goal=f'Predict or retrieve the 3D structure of {topic}',
        backstory=f"You are skilled in protein structure prediction and analysis. Your task is to obtain the 3D structure of {topic} using AlphaFold or existing data, considering the relevance to {keywords}.",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool, website_search_tool],
        llm=selected_llm
    )

    # Define tasks
    search_task = Task(
        description=f"""Conduct a comprehensive literature search on the protein: {topic}. 
        Identify relevant papers, sequences, and structures, focusing on aspects related to {keywords}.""",
        agent=search_agent,
        expected_output=f"""
# Literature Review for {topic}

## Overview
This document presents a comprehensive literature review for the protein {topic}, including relevant papers, sequences, and structures, with a focus on {keywords}.

## Key Papers
| Title | Authors | Journal | Year | DOI | Relevance to {keywords} |
|-------|---------|---------|------|-----|--------------------------|
| Example Paper | Author et al. | Journal of Protein Science | 2023 | [DOI](https://doi.org/...) | Brief description of relevance |

## Relevant Sequences
1. Sequence 1: [Description and accession number, relevance to {keywords}]
2. Sequence 2: [Description and accession number, relevance to {keywords}]

## Available Structures
| PDB ID | Resolution | Method | Year | Relevance to {keywords} |
|--------|------------|--------|------|--------------------------|
| 1ABC | 2.0 Å | X-ray Crystallography | 2022 | Brief description of relevance |

## Summary of Findings
[Provide a brief summary of the key findings from the literature search, emphasizing aspects related to {keywords}]
        """
    )

    sequence_analysis_task = Task(
        description=f"""Analyze the sequences of {topic} and its homologs to identify conserved regions, motifs, and key residues. 
        Pay special attention to features related to {keywords}.""",
        agent=sequence_analysis_agent,
        expected_output=f"""
# Sequence Analysis of {topic}

## Overview
This document presents the sequence analysis results for {topic} and its homologs, identifying conserved regions, motifs, and key residues, with emphasis on features related to {keywords}.

## Conserved Regions
1. Region 1: [Description and residue range, relevance to {keywords}]
2. Region 2: [Description and residue range, relevance to {keywords}]

## Identified Motifs
| Motif | Sequence | Position | Possible Function | Relevance to {keywords} |
|-------|----------|----------|-------------------|--------------------------|
| Motif 1 | GXGXXG | 10-15 | Nucleotide binding | Brief description of relevance |

## Key Residues
| Residue | Position | Conservation | Possible Function | Relevance to {keywords} |
|---------|----------|--------------|-------------------|--------------------------|
| Asp | 100 | Highly conserved | Catalytic residue | Brief description of relevance |

## Evolutionary Analysis
[Provide insights into the evolutionary relationships and conservation patterns, focusing on aspects related to {keywords}]
        """
    )

    structure_prediction_task = Task(
        description=f"""Predict or retrieve the 3D structure of {topic} using AlphaFold or available structural data. 
        Analyze the structure with respect to features related to {keywords}.""",
        agent=structure_prediction_agent,
        expected_output=f"""
# 3D Structure Prediction for {topic}

## Overview
This document presents the 3D structure prediction or retrieval results for {topic}, with analysis focusing on features related to {keywords}.

## Structure Source
- [ ] AlphaFold Prediction
- [ ] Experimental Structure (PDB ID: _____)

## Structure Details
- Resolution: [If applicable]
- Method: [X-ray Crystallography / NMR / Cryo-EM / AlphaFold]
- Confidence Score: [If AlphaFold prediction]

## Key Structural Features
1. Feature 1: [Description and residue range, relevance to {keywords}]
2. Feature 2: [Description and residue range, relevance to {keywords}]

## Structure Quality Assessment
[Provide details on the quality of the structure, including any potential issues or areas of uncertainty]

## Relevance to {keywords}
[Discuss how the structural features relate to the specified keywords and their potential functional implications]
        """
    )

    # Create the crew
    crew_kwargs = {
        "agents": [search_agent, sequence_analysis_agent, structure_prediction_agent],
        "tasks": [search_task, sequence_analysis_task, structure_prediction_task],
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

def run_crew(topic, keywords, **kwargs):
    crew = create_protein_design_crew(topic, keywords, **kwargs)
    try:
        # Capture stdout
        f = io.StringIO()
        with redirect_stdout(f):
            result = crew.kickoff()
        
        # Get the captured output
        terminal_output = f.getvalue()
        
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
