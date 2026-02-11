import os
import io
import sys
from contextlib import redirect_stdout
from crewai import Agent, Task, Crew, Process
from crewai_tools import SerperDevTool, FileWriterTool, FileReadTool

CREW_DESCRIPTION = """
This crew specializes in designing and detailing chemical synthesis procedures.
It consists of a synthesis route designer, a reaction conditions specialist, and a laboratory equipment expert who collaborate to create viable synthesis pathways, specify reaction conditions, and list necessary equipment and reagents.
The final outputs are provided as structured data for easy integration into laboratory protocols or research proposals.
"""

def create_synthetic_chemistry_crew(topic, keywords, **kwargs):
    # Set default values, but allow them to be overridden by kwargs
    selected_llm = kwargs.get('selected_llm', "gpt-4o-mini")
    temperature = kwargs.get('temperature', 0.1)  # Ensure temperature is obtained from kwargs
    use_memory = kwargs.get('use_memory', True)
    use_planning = kwargs.get('use_planning', True)
    process_type = kwargs.get('process_type', 'sequential')

    # Initialize tools
    serper_tool = SerperDevTool()

    # Define agents
    synthesis_route_designer = Agent(
        role='Synthesis Route Designer',
        goal=f'Design a viable synthesis route for {topic} considering {keywords}',
        backstory=f"You are an expert in organic synthesis with extensive knowledge of reaction mechanisms and synthetic strategies.",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool],
        llm=selected_llm
    )

    reaction_conditions_specialist = Agent(
        role='Reaction Conditions Specialist',
        goal=f'Determine optimal reaction conditions for each step in the synthesis of {topic}',
        backstory=f"You are a chemist specialized in optimizing reaction conditions to maximize yield and efficiency.",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool],
        llm=selected_llm
    )

    laboratory_equipment_expert = Agent(
        role='Laboratory Equipment Expert',
        goal=f'Specify all necessary equipment and reagents for the synthesis of {topic}',
        backstory=f"You are an experienced laboratory manager with in-depth knowledge of chemical equipment and reagents.",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool],
        llm=selected_llm
    )

    # Define tasks
    design_synthesis_route = Task(
        description=f"""Design a step-by-step synthesis route for {topic} considering {keywords}. Your task includes:
        1. Determining appropriate starting materials based on availability and suitability.
        2. Outlining each synthetic step with clear reagents and conditions.
        3. Considering factors such as yield, selectivity, and practical feasibility.
        4. Providing alternative routes where applicable.
        5. Justifying key steps with references to literature or established chemical principles.
        
        Return your synthesis route as a structured, step-by-step plan.""",
        agent=synthesis_route_designer,
        expected_output="A structured, step-by-step synthesis route plan."
    )

    optimize_reaction_conditions = Task(
        description=f"""For each step in the synthesis route of {topic}, determine the optimal reaction conditions. This includes:
        1. Specifying temperature, pressure, and duration for each reaction.
        2. Determining appropriate solvents and catalysts.
        3. Suggesting workup and purification procedures.
        4. Providing rationale for each condition based on chemical principles or literature precedent.
        
        Return a detailed list of optimized conditions for each synthetic step.""",
        agent=reaction_conditions_specialist,
        expected_output="A detailed list of optimized reaction conditions for each synthetic step."
    )

    compile_equipment_and_reagents = Task(
        description=f"""Compile a comprehensive list of all equipment and reagents needed for the synthesis of {topic}. Your task includes:
        1. Listing all necessary laboratory equipment, from common glassware to specialized apparatus.
        2. Specifying all required reagents, including solvents, starting materials, and auxiliary chemicals.
        3. Suggesting appropriate safety equipment and precautions for handling hazardous materials.
        4. Providing estimated quantities of reagents needed for a standard laboratory-scale synthesis.
        
        Return a detailed inventory of equipment and reagents.""",
        agent=laboratory_equipment_expert,
        expected_output="A detailed inventory of equipment and reagents for the synthesis."
    )

    # Create your crew
    crew_kwargs = {
        "agents": [synthesis_route_designer, reaction_conditions_specialist, laboratory_equipment_expert],
        "tasks": [design_synthesis_route, optimize_reaction_conditions, compile_equipment_and_reagents],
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
    crew = create_synthetic_chemistry_crew(topic, keywords, **kwargs)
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
