import io
from contextlib import redirect_stdout
from crewai import Agent, Task, Crew, Process
from crewai_tools import SerperDevTool, FileReadTool, WebsiteSearchTool

CREW_DESCRIPTION = """
This crew specializes in evaluating experimental plans using Heilmeier's Catechism.
It consists of various agents, each focusing on specific aspects of the catechism:
Reader, Objective Clarity, Current Practice Assessment, Novelty and Feasibility,
Risk Assessment, Cost and Timeline, Evaluation Metrics, and a Coordinator.
These agents collaborate to provide a comprehensive review of the experimental plan,
ensuring it meets the rigorous standards set by Heilmeier's Catechism.
The final output is a detailed critique and evaluation of the experimental plan.
"""

def create_heilmeyer_crew(topic, keywords, **kwargs):
    # Set default values, but allow them to be overridden by kwargs
    selected_llm = kwargs.get('selected_llm', "gpt-4o-mini")
    temperature = kwargs.get('temperature', 0.1)  # Ensure temperature is obtained from kwargs
    use_memory = kwargs.get('use_memory', True)
    use_planning = kwargs.get('use_planning', True)
    process_type = kwargs.get('process_type', 'sequential')

    # Initialize tools
    serper_tool = SerperDevTool()
    file_read_tool = FileReadTool()
    website_search_tool = WebsiteSearchTool()

    # Define agents
    reader_agent = Agent(
        role='Experimental Plan Reader Agent',
        goal=f'Read and understand the experimental plan for {topic}',
        backstory=f"""You are an expert in understanding and analyzing experimental plans. Your task is to read and comprehend the output files from the experimental design crew for the topic: {topic}, focusing on keywords: {keywords}.""",
        verbose=True,
        allow_delegation=False,
        tools=[file_read_tool],
        llm=selected_llm
    )

    objective_agent = Agent(
        role='Objective Clarity Agent',
        goal=f'Evaluate the clarity of objectives for {topic}',
        backstory=f"""You are skilled in evaluating the clarity and articulation of research objectives. Your task is to analyze the experimental plan and research objectives for {topic} using Heilmeier's Catechism questions 1 and 4.""",
        verbose=True,
        allow_delegation=False,
        tools=[file_read_tool],
        llm=selected_llm
    )

    practice_agent = Agent(
        role='Current Practice Assessment Agent',
        goal=f'Assess current practices in {topic}',
        backstory=f"""You are an expert in assessing current practices and their limitations in {topic}. Your task is to compare the experimental plan with current practices using Heilmeier's Catechism question 2.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool, file_read_tool],
        llm=selected_llm
    )

    novelty_agent = Agent(
        role='Novelty and Feasibility Agent',
        goal=f'Evaluate novelty and feasibility for {topic}',
        backstory=f"""You are skilled in evaluating the novelty and feasibility of proposed approaches in {topic}. Your task is to assess the experimental plan using Heilmeier's Catechism question 3.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool, file_read_tool],
        llm=selected_llm
    )

    risk_agent = Agent(
        role='Risk Assessment Agent',
        goal=f'Identify and assess risks for {topic}',
        backstory=f"""You are an expert in identifying and assessing risks in experimental plans for {topic}. Your task is to analyze the plan to identify potential risks using Heilmeier's Catechism question 5.""",
        verbose=True,
        allow_delegation=False,
        tools=[file_read_tool],
        llm=selected_llm
    )

    cost_agent = Agent(
        role='Cost and Timeline Agent',
        goal=f'Estimate cost and timeline for {topic}',
        backstory=f"""You are skilled in estimating costs and timelines for experimental plans in {topic}. Your task is to estimate the cost and timeline using Heilmeier's Catechism questions 6 and 7.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool, file_read_tool],
        llm=selected_llm
    )

    metrics_agent = Agent(
        role='Evaluation Metrics Agent',
        goal=f'Define evaluation metrics for {topic}',
        backstory=f"""You are an expert in defining evaluation metrics for experimental plans in {topic}. Your task is to propose appropriate midterm and final evaluation metrics using Heilmeier's Catechism question 8.""",
        verbose=True,
        allow_delegation=False,
        tools=[file_read_tool],
        llm=selected_llm
    )

    coordinator_agent = Agent(
        role='Catechism Review Coordinator Agent',
        goal=f'Coordinate and compile review for {topic}',
        backstory=f"""You are skilled in coordinating agent work and generating comprehensive reviews for {topic}. Your task is to coordinate the work of the other agents and create a final report based on Heilmeier's Catechism.""",
        verbose=True,
        allow_delegation=False,
        tools=[file_read_tool],
        llm=selected_llm
    )

    # Define tasks
    reader_task = Task(
        description=f"""Read and understand the experimental plan, research objectives, literature review, resource recommendations, and expert connections for {topic}.""",
        agent=reader_agent,
        expected_output="A summary of the experimental plan and related documents."
    )

    objective_task = Task(
        description=f"""Evaluate the clarity and articulation of the objectives in the experimental plan for {topic} using Heilmeier's Catechism questions 1 and 4.""",
        agent=objective_agent,
        expected_output="An evaluation of the clarity and articulation of the objectives."
    )

    practice_task = Task(
        description=f"""Assess how the experimental plan for {topic} compares to current practices and identify the limits of current approaches using Heilmeier's Catechism question 2.""",
        agent=practice_agent,
        expected_output="An assessment of the plan compared to current practices and their limitations."
    )

    novelty_task = Task(
        description=f"""Evaluate the novelty and feasibility of the proposed approach for {topic} using Heilmeier's Catechism question 3.""",
        agent=novelty_agent,
        expected_output="An evaluation of the novelty and feasibility of the proposed approach."
    )

    risk_task = Task(
        description=f"""Identify and assess the risks associated with the experimental plan for {topic} using Heilmeier's Catechism question 5.""",
        agent=risk_agent,
        expected_output="An identification and assessment of the risks associated with the plan."
    )

    cost_task = Task(
        description=f"""Estimate the cost and timeline for the experimental plan for {topic} using Heilmeier's Catechism questions 6 and 7.""",
        agent=cost_agent,
        expected_output="An estimate of the cost and timeline for the experimental plan."
    )

    metrics_task = Task(
        description=f"""Define the midterm and final evaluation metrics for {topic} using Heilmeier's Catechism question 8.""",
        agent=metrics_agent,
        expected_output="A definition of the midterm and final evaluation metrics."
    )

    coordinator_task = Task(
        description=f"""Coordinate the work of the other agents and generate a comprehensive review of the experimental plan for {topic} based on Heilmeier's Catechism.""",
        agent=coordinator_agent,
        expected_output="A comprehensive review of the experimental plan based on Heilmeier's Catechism."
    )

    # Create the crew
    crew_kwargs = {
        "agents": [reader_agent, objective_agent, practice_agent, novelty_agent, risk_agent, cost_agent, metrics_agent, coordinator_agent],
        "tasks": [reader_task, objective_task, practice_task, novelty_task, risk_task, cost_task, metrics_task, coordinator_task],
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
    crew = create_heilmeyer_crew(topic, keywords, **kwargs)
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

# Example usage
if __name__ == "__main__":
    topic = "Novel drug delivery system for cancer treatment"
    keywords = "nanoparticles, targeted delivery, chemotherapy"
    result = run_crew(topic, keywords)
    print(result)
