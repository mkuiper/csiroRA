import os
import io
import sys
from contextlib import redirect_stdout
from crewai import Agent, Task, Crew, Process
from crewai_tools import SerperDevTool, FileWriterTool, FileReadTool

CREW_DESCRIPTION = """
This crew specializes in designing and detailing chemical synthesis procedures.
It consists of a synthesis route designer who plans synthetic pathways,
a reaction conditions specialist who optimizes conditions and requirements, and
a laboratory equipment expert who specifies necessary equipment and safety measures.
The crew produces detailed synthesis protocols with step-by-step procedures,
optimized conditions, and comprehensive equipment/reagent lists.
"""

crew_name = "synthetic_chemistry"

def create_synthetic_chemistry_crew(topic, keywords, **kwargs):
    # Set default values, but allow them to be overridden by kwargs
    selected_llm = kwargs.get('selected_llm', "gpt-4o-mini")
    use_memory = kwargs.get('use_memory', True)
    use_planning = kwargs.get('use_planning', True)
    process_type = kwargs.get('process_type', 'sequential')

    # Initialize tools
    serper_tool = SerperDevTool()

    synthesis_route_designer = Agent(
        role='Synthesis Route Designer',
        goal=f'Design efficient and practical synthesis routes for {topic}, considering {keywords}',
        backstory="""You are an expert synthetic chemist with extensive experience in designing efficient synthesis routes. 
                  You excel at identifying optimal pathways and alternative approaches.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool],
        llm=selected_llm
    )

    conditions_specialist = Agent(
        role='Reaction Conditions Specialist',
        goal=f'Optimize reaction conditions and parameters for the synthesis of {topic}',
        backstory="""You are a specialist in reaction optimization with deep knowledge of chemical kinetics and thermodynamics. 
                  You excel at determining optimal conditions for maximum yield and selectivity.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool],
        llm=selected_llm
    )

    equipment_expert = Agent(
        role='Laboratory Equipment Expert',
        goal=f'Specify required equipment, reagents, and safety measures for {topic} synthesis',
        backstory="""You are an experienced laboratory manager with expertise in chemical equipment and safety protocols. 
                  You excel at specifying exact requirements for successful synthesis procedures.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool],
        llm=selected_llm
    )

    design_synthesis = Task(
        description=f"""Design a complete synthesis route for {topic}, considering {keywords}. Your task includes:
        1. Planning synthetic pathway
        2. Identifying key intermediates
        3. Suggesting alternative routes
        4. Estimating yields
        5. Noting potential challenges
        
        Present your design in this format:
        ## Synthesis Route Design
        
        ### Target Compound
        - Structure and Properties
        - Key Considerations
        
        ### Step-by-Step Synthesis
        [For each step]:
        - Reaction Type
        - Reagents Required
        - Expected Intermediate
        - Theoretical Yield
        - Potential Side Reactions
        
        ### Alternative Routes
        - Alternative Approach 1
        - Alternative Approach 2
        - Comparative Analysis
        
        ### Known Challenges
        - Potential Issues
        - Mitigation Strategies
        
        ### Literature References
        [List relevant published syntheses]""",
        agent=synthesis_route_designer,
        expected_output="A detailed synthesis route design with alternatives and considerations."
    )

    optimize_conditions = Task(
        description=f"""Optimize reaction conditions for each step in the synthesis of {topic}. Your task includes:
        1. Determining optimal conditions
        2. Selecting appropriate solvents
        3. Specifying catalysts if needed
        4. Planning workup procedures
        5. Defining quality control checks
        
        Present your specifications in this format:
        ## Reaction Conditions
        
        ### For Each Synthetic Step
        - Temperature Requirements
        - Pressure Conditions
        - Duration
        - Solvent Selection
        - Catalyst Details
        - Atmosphere Requirements
        
        ### Workup Procedures
        - Isolation Method
        - Purification Steps
        - Quality Checks
        
        ### Optimization Considerations
        - Critical Parameters
        - Monitoring Methods
        - Success Criteria
        
        ### Scale-up Considerations
        - Key Parameters
        - Adjustment Needs
        - Safety Concerns""",
        agent=conditions_specialist,
        expected_output="Detailed reaction conditions and optimization parameters for each synthetic step."
    )

    specify_requirements = Task(
        description=f"""Specify all equipment, reagents, and safety requirements for the synthesis of {topic}. Your task includes:
        1. Listing required equipment
        2. Detailing reagent specifications
        3. Providing safety protocols
        4. Suggesting monitoring equipment
        5. Specifying storage requirements
        
        Present your specifications in this format:
        ## Laboratory Requirements
        
        ### Equipment List
        - Major Equipment
        - Glassware
        - Monitoring Devices
        - Storage Equipment
        
        ### Reagents and Materials
        - Chemical List with Grades
        - Quantity Estimates
        - Storage Requirements
        - Supplier Suggestions
        
        ### Safety Requirements
        - Personal Protective Equipment
        - Ventilation Requirements
        - Waste Handling
        - Emergency Procedures
        
        ### Monitoring and Analysis
        - Required Analytical Equipment
        - Quality Control Methods
        - Record-Keeping Requirements""",
        agent=equipment_expert,
        expected_output="Comprehensive list of equipment, reagents, and safety requirements."
    )

    # Create your crew
    crew_kwargs = {
        "agents": [synthesis_route_designer, conditions_specialist, equipment_expert],
        "tasks": [design_synthesis, optimize_conditions, specify_requirements],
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
