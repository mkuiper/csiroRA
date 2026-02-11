import io
from contextlib import redirect_stdout
from crewai import Agent, Task, Crew, Process
from crewai_tools import SerperDevTool, DirectoryReadTool, FileReadTool, WebsiteSearchTool

CREW_DESCRIPTION = """
This crew specializes in discovering and analyzing software tools relevant to specific research topics.
It consists of a Software Researcher, a Software Analyzer, and a Report Writer who collaborate to identify,
evaluate, and report on software tools that align with the given research topic and keywords.
The final output provides a comprehensive report on relevant software tools in a Quarto-compatible markdown format.
"""

def create_markdown_table(headers, rows):
    """Create a markdown table from headers and rows."""
    table = "| " + " | ".join(headers) + " |\n"
    table += "| " + " | ".join(["---" for _ in headers]) + " |\n"
    for row in rows:
        table += "| " + " | ".join(row) + " |\n"
    return table

def create_software_discovery_crew(topic, keywords, **kwargs):
    # Set default values, but allow them to be overridden by kwargs
    selected_llm = kwargs.get('selected_llm', "gpt-4")
    temperature = kwargs.get('temperature', 0.1)  # Ensure temperature is obtained from kwargs
    use_memory = kwargs.get('use_memory', True)
    use_planning = kwargs.get('use_planning', True)
    process_type = kwargs.get('process_type', 'sequential')

    # Initialize tools
    serper_tool = SerperDevTool()
    directory_read_tool = DirectoryReadTool()
    file_read_tool = FileReadTool()
    website_search_tool = WebsiteSearchTool()

    # Define agents
    software_researcher = Agent(
        role='Software Researcher',
        goal=f'Identify and compile a comprehensive list of software relevant to research in {topic}',
        backstory=f"You are an expert in identifying software tools relevant to {topic}. Your deep understanding of this field allows you to quickly identify the most relevant tools that align with the keywords: {keywords}.",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool, website_search_tool],
        llm=selected_llm
    )

    software_analyzer = Agent(
        role='Software Analyzer',
        goal=f'Analyze the identified software tools relevant to {topic} research',
        backstory=f"You have extensive knowledge of software analysis and understand how various tools relate to {topic}. Your expertise lies in evaluating software features, licensing, and compatibility for projects focusing on {keywords}.",
        verbose=True,
        allow_delegation=True,
        tools=[serper_tool, website_search_tool],
        llm=selected_llm
    )

    report_writer = Agent(
        role='Report Writer',
        goal=f'Compile a comprehensive report on the software tools relevant to {topic}',
        backstory=f"You are a skilled technical writer with specific expertise in {topic}. Your ability to synthesize complex information helps researchers understand and compare various software tools related to {keywords}.",
        verbose=True,
        allow_delegation=False,
        tools=[directory_read_tool, file_read_tool],
        llm=selected_llm
    )

    # Define tasks
    identify_software = Task(
        description=f"""Conduct a comprehensive search for software tools specifically related to {topic}. 
        Focus on tools that explicitly mention or are relevant to the keywords: {keywords}. 
        Provide a list of AT LEAST 7 highly relevant software tools, including the name, main purpose, and link to the software website or repository.""",
        agent=software_researcher,
        expected_output=f"""
# Software Tools for {topic}

## Overview
This document presents a comprehensive list of software tools relevant to research in {topic}, with a focus on the keywords: {keywords}.

## Software Tools Table
{{create_markdown_table(
    ["Name", "Purpose", "Link"],
    [
        ["Example Tool", "Data Analysis", "[Website](https://example.com)"],
        # Add more rows as needed
    ]
)}}

## Detailed Descriptions

{{for tool in tools}}
### {{tool.name}}

- **Purpose:** {{tool.purpose}}
- **Relevance to {topic}:** {{tool.relevance}}
- **Alignment with keywords:**
  {{for keyword in tool.aligned_keywords}}
  - {{keyword}}
  {{endfor}}
- **[More Information]({{tool.link}})**

{{endfor}}
        """
    )

    analyze_software = Task(
        description=f"""Analyze the identified software tools in the context of {topic}. 
        Evaluate each tool's features, licensing model, and compatibility. 
        Provide a detailed analysis for each tool, including links to relevant documentation.""",
        agent=software_analyzer,
        expected_output=f"""
# Software Tool Analysis for {topic}

## Overview
This document provides a detailed analysis of the identified software tools relevant to research in {topic}, particularly focusing on the keywords: {keywords}.

## Tool Analysis

{{for tool in tools}}
### {{tool.name}}

1. **Features:**
   {{for feature in tool.features}}
   - {{feature}}
   {{endfor}}

2. **Licensing:**
   {{tool.licensing}}

3. **Compatibility:**
   {{tool.compatibility}}

4. **Relevance to {topic}:**
   {{tool.relevance_analysis}}

5. **Documentation:**
   [Link to Documentation]({{tool.documentation_link}})

{{endfor}}
        """
    )

    compile_report = Task(
        description=f"""Compile a comprehensive report on the software tools relevant to {topic}. 
        Create an overview, a table summarizing key information, and a detailed analysis of each tool. 
        Provide recommendations for tool selection based on different research scenarios related to {keywords}.""",
        agent=report_writer,
        expected_output=f"""
# Comprehensive Software Tool Report for {topic}

## Overview
This report provides a comprehensive analysis of software tools relevant to research in {topic}, with a focus on the keywords: {keywords}.

## Summary Table
{{create_markdown_table(
    ["Tool Name", "Purpose", "Key Features", "Licensing", "Compatibility"],
    [
        ["Tool 1", "Purpose 1", "Feature 1, Feature 2", "Open Source", "Windows, Linux"],
        # Add more rows as needed
    ]
)}}

## Detailed Analysis

{{for tool in tools}}
### {{tool.name}}

1. **Purpose:** {{tool.purpose}}
2. **Key Features:**
   {{for feature in tool.key_features}}
   - {{feature}}
   {{endfor}}
3. **Licensing:** {{tool.licensing}}
4. **Compatibility:** {{tool.compatibility}}
5. **Relevance to {topic}:** {{tool.relevance}}
6. **Strengths and Limitations:** {{tool.strengths_limitations}}
7. **Documentation:** [Link]({{tool.documentation_link}})

{{endfor}}

## Recommendations

### For {{scenario1}}:
{{recommendation1}}

### For {{scenario2}}:
{{recommendation2}}

## Conclusion
{{conclusion}}
        """
    )

    # Create your crew
    crew_kwargs = {
        "agents": [software_researcher, software_analyzer, report_writer],
        "tasks": [identify_software, analyze_software, compile_report],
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
    crew = create_software_discovery_crew(topic, keywords, **kwargs)
    try:
        # Capture stdout
        f = io.StringIO()
        with redirect_stdout(f):
            result = crew.kickoff()
        
        # Get the captured output
        terminal_output = f.getvalue()
        
        output = {
            "input_parameters": {
                "topic": topic,
                "keywords": keywords,
                **kwargs
            },
            "raw_output": result.raw,
            "token_usage": result.token_usage,
            "tasks_output": [],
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
