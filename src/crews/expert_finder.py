import io
from contextlib import redirect_stdout
from crewai import Agent, Task, Crew, Process
from crewai_tools import SerperDevTool, WebsiteSearchTool

CREW_DESCRIPTION = """
The Expert Finder Crew specializes in identifying and profiling experts, members, and companies in a specified field. 
This crew analyzes queries, retrieves and filters relevant data, enriches profiles, and presents a comprehensive report 
on experts and dominant companies in the given technology area.
"""
crew_name = "expert_finder"

def create_expert_finder_crew(topic, keywords, **kwargs):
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
    query_analyzer_agent = Agent(
        role='Query Analyzer',
        goal=f'Analyze the user query about the field of expertise: {topic}. Use the keywords: {keywords}. Clarify the search criteria and identify key terms and constraints.',
        backstory="""You are an expert in analyzing user queries related to finding experts or members within a specific field or organization.
        Your task is to extract relevant information from the query and identify key search criteria.""",
        verbose=True,
        allow_delegation=False,
        tools=[],
        llm=selected_llm
    )

    data_retrieval_agent = Agent(
        role='Data Retrieval Agent',
        goal=f'Retrieve relevant data about experts, members, and companies based on the analyzed query for the field: {topic}. Gather a comprehensive dataset from various sources.',
        backstory="""You are a skilled data retrieval agent who can gather information from databases, websites, and APIs.
        Your task is to collect a comprehensive dataset of potential experts, members, and relevant companies based on the provided search criteria.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool, website_search_tool],
        llm=selected_llm
    )

    profile_enrichment_agent = Agent(
        role='Profile Enrichment Agent',
        goal=f'Enrich the filtered profiles with additional information from external sources for the field: {topic}. Provide a comprehensive view of each individual\'s background, expertise, impact, and gather information on relevant companies.',
        backstory="""You are skilled at enriching profiles with valuable information from various sources.
        Your task is to enhance the filtered profiles with data such as publications, citation metrics, professional affiliations, and company details.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool, website_search_tool],
        llm=selected_llm
    )

    # Define tasks
    query_analysis_task = Task(
        description=f"""Analyze the user query about the field of expertise: {topic}. Use the keywords: {keywords}. Clarify the search criteria and identify key terms and constraints.""",
        agent=query_analyzer_agent,
        expected_output="A structured analysis of the query with identified key terms and constraints."
    )

    data_retrieval_task = Task(
        description=f"""Retrieve relevant data about experts, members, and companies based on the analyzed query for the field: {topic}. Gather a comprehensive dataset from various sources.""",
        agent=data_retrieval_agent,
        expected_output="A comprehensive dataset of potential experts, members, and relevant companies."
    )

    profile_enrichment_task = Task(
        description=f"""Enrich the filtered profiles with additional information from external sources for the field: {topic}. Provide a comprehensive view of each individual's background, expertise, impact, and gather information on relevant companies.""",
        agent=profile_enrichment_agent,
        expected_output="Enriched profiles of experts and companies with comprehensive background information."
    )

    # Create your crew
    crew_kwargs = {
        "agents": [query_analyzer_agent, data_retrieval_agent, profile_enrichment_agent],
        "tasks": [query_analysis_task, data_retrieval_task, profile_enrichment_task],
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
    crew = create_expert_finder_crew(topic, keywords, **kwargs)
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
