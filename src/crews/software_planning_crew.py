import os
import io
import sys
from contextlib import redirect_stdout
from crewai import Agent, Task, Crew, Process
from crewai_tools import SerperDevTool, FileWriterTool, FileReadTool

CREW_DESCRIPTION = """
This crew specializes in planning and architecting software solutions for research problems.
It consists of a requirements analyst who defines the project scope, a solution architect who designs the system architecture,
a technology evaluator who researches and recommends technology stacks, and a development strategist who creates the implementation plan.
The crew produces a comprehensive software development blueprint that can be used by development teams or automated systems
to implement the solution.
"""

crew_name = "software_planning"

def create_software_planning_crew(topic, keywords, **kwargs):
    # Set default values, but allow them to be overridden by kwargs
    selected_llm = kwargs.get('selected_llm', "gpt-4o-mini")
    temperature = kwargs.get('temperature', 0.1)
    use_memory = kwargs.get('use_memory', True)
    use_planning = kwargs.get('use_planning', True)
    process_type = kwargs.get('process_type', 'sequential')

    # Initialize tools
    serper_tool = SerperDevTool()

    requirements_analyst = Agent(
        role='Requirements Analyst',
        goal=f'Analyze research problem and define comprehensive software requirements for {topic}',
        backstory="""You are an experienced requirements analyst specialized in research software. 
                  You excel at transforming complex research needs into clear software requirements 
                  and defining practical MVP scopes.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool],
        llm=selected_llm
    )

    solution_architect = Agent(
        role='Solution Architect',
        goal=f'Design comprehensive system architecture and technical specifications for {topic}',
        backstory="""You are a skilled solution architect with extensive experience in research software design. 
                  You excel at creating scalable architectures that meet both immediate and future needs.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool],
        llm=selected_llm
    )

    technology_evaluator = Agent(
        role='Technology Evaluator',
        goal=f'Research and evaluate optimal technology stack and libraries for {topic}',
        backstory="""You are a technology expert specialized in research software stacks. 
                  You excel at comparing technologies and making well-reasoned recommendations 
                  based on project requirements.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool],
        llm=selected_llm
    )

    development_strategist = Agent(
        role='Development Strategist',
        goal=f'Create comprehensive implementation strategy and development roadmap for {topic}',
        backstory="""You are a seasoned development strategist with expertise in research software projects. 
                  You excel at creating practical implementation plans and identifying potential risks.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool],
        llm=selected_llm
    )

    analyze_requirements = Task(
        description=f"""Analyze the software requirements for {topic}, focusing on {keywords}. Your task includes:
        1. Defining core problem statement and objectives
        2. Creating comprehensive requirements specification
        3. Determining MVP scope and full solution scope
        4. Identifying integration requirements and constraints
        
        Present your analysis in this format:
        # Requirements Analysis
        
        ## Problem Statement
        [Clear statement of the problem to be solved]
        
        ## Objectives
        [List of specific objectives]
        
        ## Requirements Specification
        ### Core Features
        [List of essential features]
        
        ### MVP Scope
        [Definition of MVP features and boundaries]
        
        ### Full Solution Scope
        [Comprehensive feature set for full solution]
        
        ### Integration Requirements
        [List of integration points and requirements]
        
        ### Constraints
        [Technical, resource, or other constraints]
        
        ## Success Criteria
        [Measurable criteria for success]""",
        agent=requirements_analyst,
        expected_output="A comprehensive requirements analysis document."
    )

    design_architecture = Task(
        description=f"""Design the system architecture for {topic} based on the requirements analysis. Your task includes:
        1. Creating high-level system architecture
        2. Designing detailed component structure
        3. Defining interfaces and data flows
        4. Specifying technical requirements
        
        Present your design in this format:
        # System Architecture
        
        ## High-Level Architecture
        [System component diagram and description]
        
        ## Component Design
        [Detailed component specifications]
        
        ### Data Flow
        [Data flow diagrams and descriptions]
        
        ### Interface Definitions
        [API and interface specifications]
        
        ## Technical Requirements
        ### Performance Requirements
        [Performance specifications]
        
        ### Security Requirements
        [Security considerations and requirements]
        
        ### Scalability Design
        [Scalability approach and considerations]""",
        agent=solution_architect,
        expected_output="A detailed system architecture document."
    )

    evaluate_technology = Task(
        description=f"""Research and evaluate technology stack options for {topic}, considering {keywords}. Your task includes:
        1. Analyzing existing similar solutions
        2. Evaluating potential libraries and frameworks
        3. Comparing technology stack options
        4. Making specific recommendations
        
        Present your evaluation in this format:
        # Technology Stack Analysis
        
        ## Existing Solutions
        [Analysis of similar existing solutions]
        
        ## Technology Stack Recommendations
        ### Core Technologies
        [Recommended core technologies with rationale]
        
        ### Libraries & Frameworks
        [Detailed evaluation of recommended libraries]
        - Library Name
          * Purpose
          * Pros/Cons
          * Community Activity
          * Integration Considerations
        
        ### Alternative Options
        [Alternative technology choices with trade-off analysis]""",
        agent=technology_evaluator,
        expected_output="A comprehensive technology stack evaluation."
    )

    create_implementation_plan = Task(
        description=f"""Develop implementation strategy and roadmap for {topic}. Your task includes:
        1. Creating detailed implementation blueprint
        2. Developing MVP roadmap
        3. Planning testing strategy
        4. Preparing development handoff package
        
        Present your plan in this format:
        # Implementation Blueprint
        
        ## Directory Structure
        [Recommended project structure]
        
        ## Implementation Roadmap
        ### Phase 1 (MVP)
        [Detailed MVP implementation plan]
        
        ### Future Phases
        [Roadmap for post-MVP development]
        
        ## Development Guidelines
        [Coding standards and best practices]
        
        ## Testing Strategy
        [Comprehensive testing approach]
        
        ## Resource Requirements
        [Required resources and expertise]
        
        ## Risk Assessment
        [Potential risks and mitigation strategies]
        
        ## Development Handoff Package
        [Specifications for development team]""",
        agent=development_strategist,
        expected_output="A comprehensive implementation plan and development blueprint."
    )

    # Create your crew
    crew_kwargs = {
        "agents": [requirements_analyst, solution_architect, technology_evaluator, development_strategist],
        "tasks": [analyze_requirements, design_architecture, evaluate_technology, create_implementation_plan],
        "verbose": True,
        "process": Process.sequential if process_type.lower() == "sequential" else Process.hierarchical,
        "memory": use_memory,
        "planning": use_planning
    }

    # Add manager_llm for hierarchical process
    if process_type.lower() == "hierarchical":
        manager_llm = kwargs.get('manager_llm', selected_llm)
        crew_kwargs["manager_llm"] = manager_llm

    crew = Crew(**crew_kwargs)

    return crew

def run_crew(topic, keywords, **kwargs):
    crew = create_software_planning_crew(topic, keywords, **kwargs)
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
