# src/utils/crew_functions.py

from crewai import Agent, Task, Crew, Process
import inspect

def create_and_run_crew(**kwargs):
    print("Debug: create_and_run_crew function called")
    print("Debug: Function Signature", inspect.signature(create_and_run_crew))
    print("Debug: Arguments received", kwargs)

    # Extract arguments from kwargs with default values
    crew_type = kwargs.get('crew_type')
    topic = kwargs.get('topic')
    keywords = kwargs.get('keywords')
    use_memory = kwargs.get('use_memory', False)
    use_planning = kwargs.get('use_planning', False)
    process_type = kwargs.get('process_type', 'Sequential')
    output_dir = kwargs.get('output_dir', '')
    selected_llm = kwargs.get('selected_llm', 'gpt-3.5-turbo')

    # Create agents
    researcher = Agent(
        role='Researcher',
        goal='Conduct thorough research on the given topic',
        backstory='You are an expert researcher with years of experience in various fields.',
        verbose=True,
        allow_delegation=False,
        llm=selected_llm
    )

    analyst = Agent(
        role='Analyst',
        goal='Analyze and synthesize research findings',
        backstory='You are a skilled analyst capable of drawing insights from complex data.',
        verbose=True,
        allow_delegation=False,
        llm=selected_llm
    )

    # Create tasks based on crew_type
    if crew_type == "Literature Review":
        tasks = [
            Task(description=f'Conduct a comprehensive literature review on the topic: {topic}. Focus on the following keywords: {keywords}', agent=researcher),
            Task(description='Analyze the literature review findings and provide a concise summary with key insights.', agent=analyst)
        ]
    elif crew_type == "Data Analysis":
        tasks = [
            Task(description=f'Gather and analyze relevant data on the topic: {topic}. Consider the keywords: {keywords}', agent=researcher),
            Task(description='Perform in-depth data analysis and provide key statistical insights and visualizations.', agent=analyst)
        ]
    elif crew_type == "Experimental Design":
        tasks = [
            Task(description=f'Design a robust scientific experiment to investigate: {topic}. Consider these keywords: {keywords}', agent=researcher),
            Task(description='Develop a detailed experimental protocol and analyze potential outcomes.', agent=analyst)
        ]
    elif crew_type == "Market Research":
        tasks = [
            Task(description=f'Conduct comprehensive market research on: {topic}. Focus on these keywords: {keywords}', agent=researcher),
            Task(description='Analyze market trends, consumer behavior, and competitive landscape. Provide actionable insights.', agent=analyst)
        ]
    else:
        raise ValueError(f"Unknown crew type: {crew_type}")

    # Create crew
    crew = Crew(
        agents=[researcher, analyst],
        tasks=tasks,
        verbose=2,
        process=Process.sequential if process_type == "Sequential" else Process.hierarchical,
        memory=use_memory,
        planning=use_planning
    )

    # Run the crew
    result = crew.kickoff()

    return result


