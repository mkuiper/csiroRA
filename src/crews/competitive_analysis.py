import io
from contextlib import redirect_stdout
from crewai import Agent, Task, Crew, Process
from crewai_tools import SerperDevTool, WebsiteSearchTool

CREW_DESCRIPTION = """
This crew specializes in conducting comprehensive competitive analysis for specific markets or industries.
It consists of a Competitor Researcher, Competitor Analyzer, Market Researcher, and Report Writer who collaborate to create a detailed competitive analysis report.
"""
crew_name = "competitive_analysis"

def create_competitive_analysis_crew(topic, keywords, **kwargs):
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
    competitor_researcher = Agent(
        role='Competitor Researcher',
        goal=f'Identify the main competitors in the {topic} market',
        backstory=f"You are an expert in identifying competitors in specific markets. Your task is to conduct research and compile a list of the main competitors in the {topic} market, considering keywords: {keywords}.",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool, website_search_tool],
        llm=selected_llm
    )

    competitor_analyzer = Agent(
        role='Competitor Analyzer',
        goal=f'Analyze the identified competitors in the {topic} market',
        backstory=f"You are skilled in analyzing competitors and gathering relevant information about their offerings, strategies, and market positioning in the {topic} market.",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool, website_search_tool],
        llm=selected_llm
    )

    market_researcher = Agent(
        role='Market Researcher',
        goal=f'Conduct market research on the {topic} market',
        backstory=f"You are an expert in market research and gathering insights on target markets and customer needs in the {topic} market.",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool, website_search_tool],
        llm=selected_llm
    )

    report_writer = Agent(
        role='Report Writer',
        goal=f'Compile a comprehensive competitive analysis report for the {topic} market',
        backstory=f"You are an expert in writing clear, concise, and visually appealing reports. Your task is to compile a comprehensive competitive analysis report for the {topic} market based on the gathered information.",
        verbose=True,
        allow_delegation=False,
        tools=[],
        llm=selected_llm
    )

    # Define tasks
    research_task = Task(
        description=f"Identify the main competitors in the {topic} market. For each competitor, provide their name, website URL, and a brief description of their offerings.",
        agent=competitor_researcher,
        expected_output="A structured summary of identified competitors."
    )

    analysis_task = Task(
        description=f"Analyze the identified competitors in the {topic} market. For each competitor, gather information on their product features, pricing, target customers, marketing strategies, strengths, weaknesses, and unique selling points.",
        agent=competitor_analyzer,
        expected_output="A structured analysis of competitors."
    )

    market_research_task = Task(
        description=f"Conduct market research to gather insights on the {topic} market. Include key market trends, customer preferences, and industry benchmarks.",
        agent=market_researcher,
        expected_output="A structured summary of market research findings."
    )

    report_task = Task(
        description=f"Compile a comprehensive competitive analysis report for the {topic} market. Include an executive summary, a comparison table of key competitors, detailed profiles of each competitor, and insights on market trends and opportunities.",
        agent=report_writer,
        expected_output="A structured competitive analysis report."
    )

    # Create the crew
    crew_kwargs = {
        "agents": [competitor_researcher, competitor_analyzer, market_researcher, report_writer],
        "tasks": [research_task, analysis_task, market_research_task, report_task],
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
    crew = create_competitive_analysis_crew(topic, keywords, **kwargs)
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
