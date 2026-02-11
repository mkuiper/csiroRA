import os
import io
import sys
from contextlib import redirect_stdout
from crewai import Agent, Task, Crew, Process
from crewai_tools import SerperDevTool, FileWriterTool, FileReadTool

CREW_DESCRIPTION = """
This crew specializes in identifying promising research gaps and novel scientific directions.
It consists of a research landscape analyst who maps the current research state, a gap analysis specialist who identifies
unexplored areas, and a strategic research advisor who evaluates opportunities and recommends research directions.
The crew produces a comprehensive analysis of research gaps with supporting evidence, stakeholder analysis, and strategic recommendations.
"""

crew_name = "research_gap_analysis"

def create_research_gap_crew(topic, keywords, **kwargs):
    # Set default values, but allow them to be overridden by kwargs
    selected_llm = kwargs.get('selected_llm', "gpt-4o-mini")
    use_memory = kwargs.get('use_memory', True)
    use_planning = kwargs.get('use_planning', True)
    process_type = kwargs.get('process_type', 'sequential')

    # Initialize tools
    serper_tool = SerperDevTool()

    research_landscape_analyst = Agent(
        role='Research Landscape Analyst',
        goal=f'Map and analyze the current research landscape for {topic}, with focus on {keywords}',
        backstory="""You are an expert research analyst with extensive experience in bibliometric analysis and research trend identification. 
                  You excel at identifying key papers, researchers, and institutions in scientific fields.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool],
        llm=selected_llm
    )

    gap_analysis_specialist = Agent(
        role='Gap Analysis Specialist',
        goal=f'Identify unexplored research areas and opportunities within {topic}, particularly relating to {keywords}',
        backstory="""You are a specialized analyst skilled in identifying research gaps and unexplored opportunities. 
                  You have a talent for spotting missing connections and underserved areas in scientific research.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool],
        llm=selected_llm
    )

    strategic_research_advisor = Agent(
        role='Strategic Research Advisor',
        goal=f'Evaluate research opportunities and provide strategic recommendations for {topic} research directions',
        backstory="""You are a seasoned research strategist with expertise in evaluating scientific opportunities 
                  and providing actionable research recommendations. You excel at identifying high-impact research directions.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool],
        llm=selected_llm
    )

    analyze_landscape = Task(
        description=f"""Analyze the current research landscape for {topic}, focusing on {keywords}. Your task includes:
        1. Identifying key research threads and trends
        2. Finding major publications and their DOIs
        3. Mapping active research groups and institutions
        4. Identifying relevant companies and industry players
        5. Analyzing current funding patterns
        
        Present your findings in this format:
        ## Current Research Landscape
        
        ### Key Research Threads
        [List major research directions with brief descriptions]
        
        ### Major Publications
        [List key papers with DOIs and brief significance]
        
        ### Active Research Groups
        [List major institutions and research groups]
        
        ### Industry Landscape
        [List relevant companies and their focus areas]
        
        ### Funding Trends
        [Describe major funding patterns and sources]""",
        agent=research_landscape_analyst,
        expected_output="A comprehensive analysis of the current research landscape with key stakeholders and references."
    )

    identify_gaps = Task(
        description=f"""Analyze the research landscape for {topic} and identify significant gaps and opportunities, particularly relating to {keywords}. Your task includes:
        1. Identifying methodological gaps
        2. Finding unexplored combinations of approaches
        3. Spotting underserved research areas
        4. Analyzing commercial vs academic gaps
        5. Providing evidence for each identified gap
        
        Present your findings in this format:
        ## Research Gaps Analysis
        
        ### Methodological Gaps
        [List gaps in current research methods]
        
        ### Unexplored Combinations
        [List promising unexplored combinations of approaches]
        
        ### Underserved Areas
        [List research areas needing more attention]
        
        ### Commercial Opportunities
        [List gaps between academic research and industry needs]
        
        ### Supporting Evidence
        [Provide evidence for each identified gap]""",
        agent=gap_analysis_specialist,
        expected_output="A detailed analysis of research gaps with supporting evidence."
    )

    develop_recommendations = Task(
        description=f"""Evaluate identified research gaps in {topic} and develop strategic recommendations, considering {keywords}. Your task includes:
        1. Evaluating and ranking research opportunities
        2. Assessing resource requirements
        3. Identifying potential collaborators
        4. Developing implementation strategies
        5. Conducting risk assessment
        
        Present your recommendations in this format:
        ## Strategic Recommendations
        
        ### Top Research Opportunities
        [Ranked list of opportunities with rationale]
        
        ### Required Resources
        [List of necessary resources and expertise]
        
        ### Potential Collaborators
        - Academic Institutions: [List with rationale]
        - Industry Partners: [List with rationale]
        - Research Groups: [List with rationale]
        
        ### Implementation Strategy
        [Strategic approach for each opportunity]
        
        ### Risk Assessment
        [Analysis of potential risks and mitigation strategies]""",
        agent=strategic_research_advisor,
        expected_output="A comprehensive set of strategic recommendations with implementation details."
    )

    # Create your crew
    crew_kwargs = {
        "agents": [research_landscape_analyst, gap_analysis_specialist, strategic_research_advisor],
        "tasks": [analyze_landscape, identify_gaps, develop_recommendations],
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
    crew = create_research_gap_crew(topic, keywords, **kwargs)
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
