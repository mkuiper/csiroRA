import os
import io
import sys
from contextlib import redirect_stdout
from crewai import Agent, Task, Crew, Process
from crewai_tools import SerperDevTool, FileWriterTool, FileReadTool

CREW_DESCRIPTION = """
This crew specializes in generating and evaluating innovative ideas around specific topics.
It consists of a trend analyst who researches current developments, an innovation strategist who generates novel concepts,
and a feasibility assessor who evaluates and ranks ideas. The crew produces a structured list of the top 5 most promising
innovative ideas, complete with supporting research and practical implementation considerations.
"""

crew_name = "idea_innovation"

def create_idea_innovation_crew(topic, keywords, **kwargs):
    # Set default values, but allow them to be overridden by kwargs
    selected_llm = kwargs.get('selected_llm', "gpt-4o-mini")
    temperature = kwargs.get('temperature', 0.1)  # Ensure temperature is obtained from kwargs
    use_memory = kwargs.get('use_memory', True)
    use_planning = kwargs.get('use_planning', True)
    process_type = kwargs.get('process_type', 'sequential')

    # Initialize tools
    serper_tool = SerperDevTool()

    trend_analyst = Agent(
        role='Trend Analyst',
        goal=f'Research and analyze current trends, breakthroughs, and unexplored opportunities related to {topic}',
        backstory="You are an expert research analyst specializing in identifying emerging trends and opportunities. You excel at synthesizing information from various sources to spot potential breakthrough areas.",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool],
        llm=selected_llm
    )

    innovation_strategist = Agent(
        role='Innovation Strategist',
        goal=f'Generate novel, groundbreaking ideas that build upon identified trends and opportunities in {topic}',
        backstory="You are a visionary innovator with a talent for combining insights into revolutionary new concepts. You think outside conventional boundaries to generate truly novel solutions.",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool],
        llm=selected_llm
    )

    feasibility_assessor = Agent(
        role='Feasibility Assessor',
        goal=f'Evaluate, rank, and refine innovative ideas to identify the top 5 most promising concepts',
        backstory="You are an experienced innovation evaluator with expertise in assessing both practical feasibility and breakthrough potential. You excel at identifying which novel ideas have the highest chance of successful implementation.",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool],
        llm=selected_llm
    )

    analyze_trends = Task(
        description=f"""Research and analyze current trends and opportunities in {topic}, focusing on {keywords}. Your task includes:
        1. Conducting thorough research using the search tool to identify current trends, breakthroughs, and developments
        2. Analyzing existing solutions and their limitations
        3. Identifying unexplored areas and opportunities
        4. Examining cross-industry applications and potential
        
        Return your analysis as a structured summary including:
        - Key Trends: List of current major trends
        - Gaps: Identified unexplored areas
        - Opportunities: Potential areas for innovation
        - Cross-Industry Insights: Relevant developments from other fields""",
        agent=trend_analyst,
        expected_output="A structured analysis of trends and opportunities with supporting research."
    )

    generate_ideas = Task(
        description=f"""Generate at least 10 innovative ideas related to {topic} based on the trend analysis, incorporating {keywords}. Your task includes:
        1. Creating novel concepts that address identified opportunities
        2. Researching similar existing solutions using the search tool
        3. Developing unique approaches that go beyond current solutions
        4. Describing potential applications and benefits
        
        Format each idea as follows:
        - Idea Name: [Concise title]
        - Description: [2-3 sentences explaining the concept]
        - Innovation Factor: [What makes this truly novel]
        - Potential Impact: [Expected benefits and applications]
        - Related Research: [Relevant findings from search tool]""",
        agent=innovation_strategist,
        expected_output="A structured list of at least 10 innovative ideas with detailed descriptions."
    )

    assess_and_rank = Task(
        description=f"""Evaluate all generated ideas for {topic} and identify the top 5 most promising concepts. Your task includes:
        1. Assessing each idea's feasibility and potential impact
        2. Researching similar implementations or attempts using the search tool
        3. Ranking ideas based on innovation, feasibility, and potential impact
        4. Providing detailed analysis of the top 5 selections
        
        Present the top 5 ideas in this format:
        ---
        ## Top 5 Innovative Ideas for {topic}

        1. [Idea Name]
           - Description: [Clear explanation]
           - Innovation Factor: [What makes it unique]
           - Feasibility Score (1-10): [Score with brief justification]
           - Impact Potential (1-10): [Score with brief justification]
           - Implementation Considerations: [Key points for practical execution]
           - Supporting Research: [Relevant findings from search tool]

        [Repeat for all 5 ideas]
        
        ## Selection Rationale
        [Explain why these 5 ideas were selected and ranked in this order]
        ---""",
        agent=feasibility_assessor,
        expected_output="A structured analysis of the top 5 ideas with detailed assessments and rankings."
    )

    # Create your crew
    crew_kwargs = {
        "agents": [trend_analyst, innovation_strategist, feasibility_assessor],
        "tasks": [analyze_trends, generate_ideas, assess_and_rank],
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
    crew = create_idea_innovation_crew(topic, keywords, **kwargs)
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
