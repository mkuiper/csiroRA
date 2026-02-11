import os
import io
import sys
from contextlib import redirect_stdout
from crewai import Agent, Task, Crew, Process
from crewai_tools import SerperDevTool, CodeInterpreterTool

CREW_DESCRIPTION = """
This crew specializes in developing and executing Python code solutions.
It consists of a requirements analyst who defines the coding requirements,
a solution architect who designs the code structure, and a code developer who implements
and tests the solution. The crew produces functional Python code along with
documentation and testing procedures.
"""

crew_name = "code_development"

def create_code_development_crew(topic, keywords, **kwargs):
    # Set default values, but allow them to be overridden by kwargs
    selected_llm = kwargs.get('selected_llm', "gpt-4")  # Using GPT-4 by default for better code generation
    use_memory = kwargs.get('use_memory', True)
    use_planning = kwargs.get('use_planning', True)
    process_type = kwargs.get('process_type', 'sequential')

    # Initialize tools
    serper_tool = SerperDevTool()
    code_tool = CodeInterpreterTool()

    requirements_analyst = Agent(
        role='Requirements Analyst',
        goal=f'Analyze and define coding requirements for {topic}',
        backstory="""You are an experienced technical analyst specialized in 
                  translating business requirements into clear coding specifications.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool],
        llm=selected_llm
    )

    solution_architect = Agent(
        role='Solution Architect',
        goal=f'Design code structure and architecture for {topic}',
        backstory="""You are a senior software architect with expertise in 
                  designing efficient and maintainable Python applications.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool],
        llm=selected_llm
    )

    code_developer = Agent(
        role='Code Developer',
        goal=f'Implement and test Python code solution for {topic}',
        backstory="""You are a skilled Python developer with extensive experience
                  in implementing and testing complex applications.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool, code_tool],
        allow_code_execution=True,
        llm=selected_llm
    )

    analyze_requirements = Task(
        description=f"""Analyze and define coding requirements for {topic}, focusing on {keywords}. Your task includes:
        1. Defining core functionality requirements
        2. Specifying input/output requirements
        3. Identifying required libraries and dependencies
        4. Establishing performance criteria
        
        Present your analysis in this format:
        # Coding Requirements
        
        ## Core Functionality
        [List of required features and functions]
        
        ## Input/Output Specifications
        [Detailed I/O requirements]
        
        ## Dependencies
        [Required libraries and versions]
        
        ## Performance Criteria
        [Performance requirements and constraints]""",
        agent=requirements_analyst,
        expected_output="A comprehensive coding requirements document."
    )

    design_solution = Task(
        description=f"""Design the code structure for {topic} based on the requirements. Your task includes:
        1. Creating overall code architecture
        2. Defining class/function structures
        3. Specifying data structures
        4. Planning error handling
        
        Present your design in this format:
        # Code Design
        
        ## Architecture Overview
        [High-level design description]
        
        ## Class/Function Structure
        [Detailed structure specifications]
        
        ## Data Structures
        [Data structure definitions]
        
        ## Error Handling
        [Error handling strategy]""",
        agent=solution_architect,
        expected_output="A detailed code design document."
    )

    implement_code = Task(
        description=f"""Implement the Python code solution for {topic} based on the requirements and design. Your task includes:
        1. Writing the code implementation
        2. Implementing error handling
        3. Adding documentation
        4. Writing unit tests
        5. Testing the implementation
        
        Present your implementation in this format:
        # Code Implementation
        
        ## Source Code
        ```python
        [Complete implementation]
        ```
        
        ## Unit Tests
        ```python
        [Test implementation]
        ```
        
        ## Execution Results
        [Results of code execution and testing]
        
        ## Documentation
        [Usage instructions and API documentation]""",
        agent=code_developer,
        expected_output="A complete code implementation with tests and documentation."
    )

    # Create your crew
    crew_kwargs = {
        "agents": [requirements_analyst, solution_architect, code_developer],
        "tasks": [analyze_requirements, design_solution, implement_code],
        "verbose": True,
        "process": Process.sequential if process_type.lower() == "sequential" else Process.hierarchical,
        "memory": use_memory,
        "planning": use_planning
    }

    if process_type.lower() == "hierarchical":
        crew_kwargs["manager_llm"] = selected_llm

    crew = Crew(**crew_kwargs)
    return crew

def run_crew(topic, keywords, **kwargs):
    crew = create_code_development_crew(topic, keywords, **kwargs)
    try:
        f = io.StringIO()
        with redirect_stdout(f):
            result = crew.kickoff()
        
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
                "model": kwargs.get("selected_llm", "gpt-4"),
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
