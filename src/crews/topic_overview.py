import os
import io
import sys
from contextlib import redirect_stdout
from crewai import Agent, Task, Crew, Process
from crewai_tools import SerperDevTool, FileWriterTool, FileReadTool


CREW_DESCRIPTION = """
This crew specializes in creating comprehensive topic overviews.
It consists of a literature reviewer, a content writer, and a bibliography compiler who collaborate to research, synthesize, and document information on a given topic.
The final outputs are provided as structured data for easy integration into reports or presentations.
"""
crew_name = "topic_overview"

def create_topic_overview_crew(topic, keywords, **kwargs):
    # Set default values, but allow them to be overridden by kwargs
    selected_llm = kwargs.get('selected_llm', "gpt-4o-mini")
    temperature = kwargs.get('temperature', 0.1)  # Ensure temperature is obtained from kwargs
    use_memory = kwargs.get('use_memory', True)
    use_planning = kwargs.get('use_planning', True)
    process_type = kwargs.get('process_type', 'sequential')

    # Initialize tools
    serper_tool = SerperDevTool()

    # Define agents
    literature_reviewer = Agent(
        role='Literature Reviewer',
        goal=f'Conduct a comprehensive and diverse literature review on {topic}, focusing on keywords: {keywords}',
        backstory=f"You are an expert in {topic} with a keen eye for identifying key research trends and findings from diverse sources.",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool],
        llm=selected_llm
    )

    content_writer = Agent(
        role='Content Writer',
        goal=f'Synthesize research findings into a clear, structured document about {topic}, emphasizing aspects related to {keywords}',
        backstory=f"You are a skilled technical writer with expertise in creating well-structured, informative documents.",
        verbose=True,
        allow_delegation=False,
        llm=selected_llm
    )

    bibliography_compiler = Agent(
        role='Bibliography Compiler',
        goal=f'Compile a comprehensive bibliography of sources related to {topic}, with special attention to those addressing {keywords}',
        backstory=f"You are a meticulous researcher with expertise in citation management.",
        verbose=True,
        allow_delegation=False,
        llm=selected_llm
    )

    # Define tasks
    conduct_literature_review = Task(
        description=f"""Perform a comprehensive and diverse literature review on {topic}, with a focus on {keywords}. Your task includes:
        1. Identifying and analyzing key papers from diverse sources, avoiding repetition.
        2. Summarizing major findings and current research trends from various perspectives.
        3. Highlighting the intersection of {keywords} with {topic} across different sub-fields or approaches.
        4. Identifying gaps in current research, especially regarding {keywords}, from multiple viewpoints.
        5. Assessing the impact and relevance of {keywords} on {topic} in different contexts.
        
        Return your findings as a structured summary.""",
        agent=literature_reviewer,
        expected_output="A structured summary of the literature review findings."
    )

    write_overview_document = Task(
        description=f"""Create a structured overview document about {topic} and keywords: {keywords}.
        Synthesize the findings from the literature review into a well-structured overview.
        Include sections for introduction, methodology, findings, discussion, and conclusion. 
        
        Return the overview as a structured document.""",
        agent=content_writer,
        expected_output="A structured overview document synthesizing the research findings."
    )

    compile_bibliography = Task(
        description=f"""Compile a comprehensive bibliography of all sources used in the {topic} overview, with special attention to those addressing {keywords}. 
        Ensure that each entry is complete and accurately formatted.
        
        Return the bibliography as a list of formatted citations.""",
        agent=bibliography_compiler,
        expected_output="A list of formatted citations for the bibliography."
    )

    # Create your crew with tenant configuration
    crew_kwargs = {
        "agents": [literature_reviewer, content_writer, bibliography_compiler],
        "tasks": [conduct_literature_review, write_overview_document, compile_bibliography],
        "verbose": True,
        "process": Process.sequential if process_type.lower() == "sequential" else Process.hierarchical,
        "memory": use_memory,
        "planning": use_planning,
        "tenant_id": "default"
    }

    # Add manager_llm for hierarchical process
    if process_type.lower() == "hierarchical":
        manager_llm = kwargs.get('manager_llm', selected_llm)
        manager_temperature = kwargs.get('manager_temperature', temperature)
        crew_kwargs["manager_llm"] = manager_llm

    crew = Crew(**crew_kwargs)
    return crew

def run_crew(topic, keywords, **kwargs):
    crew = create_topic_overview_crew(topic, keywords, **kwargs)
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

