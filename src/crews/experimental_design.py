import os
import io
import sys
from contextlib import redirect_stdout
from crewai import Agent, Task, Crew, Process
from crewai_tools import SerperDevTool, FileWriterTool, FileReadTool

CREW_DESCRIPTION = """
This crew specializes in designing robust scientific experiments.
It consists of a methodology expert who develops and refines hypotheses and experimental approaches,
a statistical design specialist who ensures statistical validity and power, and a validation protocol
designer who develops quality control measures and validation methods. The crew produces comprehensive
experimental protocols with clear hypotheses, controls, statistical power analysis, and validation methods.
"""

crew_name = "experimental_design"

def create_experimental_design_crew(topic, keywords, **kwargs):
    # Set default values, but allow them to be overridden by kwargs
    selected_llm = kwargs.get('selected_llm', "gpt-4o-mini")
    use_memory = kwargs.get('use_memory', True)
    use_planning = kwargs.get('use_planning', True)
    process_type = kwargs.get('process_type', 'sequential')

    # Initialize tools
    serper_tool = SerperDevTool()

    methodology_expert = Agent(
        role='Methodology Expert',
        goal=f'Design robust experimental approach for investigating {topic}, with focus on {keywords}',
        backstory="""You are an expert research methodologist with extensive experience in experimental design. 
                  You excel at developing clear hypotheses and designing appropriate experimental approaches.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool],
        llm=selected_llm
    )

    statistical_specialist = Agent(
        role='Statistical Design Specialist',
        goal=f'Develop statistically robust experimental design for {topic}, ensuring proper power and validity',
        backstory="""You are a statistical expert specializing in experimental design and analysis. 
                  You excel at determining appropriate sample sizes, statistical tests, and ensuring experimental power.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool],
        llm=selected_llm
    )

    validation_expert = Agent(
        role='Validation Protocol Designer',
        goal=f'Design comprehensive validation and quality control protocols for {topic} experiments',
        backstory="""You are an expert in experimental validation and quality control. 
                  You excel at designing robust validation protocols and quality control measures.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool],
        llm=selected_llm
    )

    analyze_and_formulate = Task(
        description=f"""Analyze the research topic '{topic}' and develop a clear, testable hypothesis. Your task includes:
        1. Analyzing the research question
        2. Formulating clear hypotheses
        3. Identifying experiment type
        4. Defining measurable outcomes
        5. Researching similar experimental approaches
        
        Present your analysis in this format:
        ## Research Analysis
        - Research Domain: [Field/Area]
        - Context: [Background]
        
        ## Hypothesis Formulation
        - Primary Research Question
        - Primary Hypothesis (H1)
        - Null Hypothesis (H0)
        - Secondary Hypotheses (if applicable)
        
        ## Experiment Classification
        - Recommended Design Type
        - Justification
        - Key Considerations
        
        ## Measurable Outcomes
        - Primary Outcome
        - Secondary Outcomes
        - Expected Effect Sizes
        
        ## Similar Approaches
        [List relevant published methods with DOIs]""",
        agent=methodology_expert,
        expected_output="A comprehensive analysis of the research question with clear hypotheses and experimental classification."
    )

    design_statistical_approach = Task(
        description=f"""Design a statistical approach for the experimental investigation of {topic}. Based on the hypothesis and experiment type, develop a complete statistical design. Your task includes:
        1. Determining appropriate sample sizes
        2. Designing randomization and blocking strategies
        3. Selecting statistical tests
        4. Conducting power analysis
        5. Defining success metrics
        
        Present your design in this format:
        ## Statistical Design
        
        ### Sample Size Analysis
        - Required Sample Size
        - Calculations and Justification
        - Power Analysis Results
        
        ### Randomization Strategy
        - Method
        - Implementation
        - Blocking (if applicable)
        
        ### Statistical Analysis Plan
        - Primary Analysis Method
        - Secondary Analyses
        - Multiple Testing Corrections
        
        ### Success Metrics
        - Primary Endpoint
        - Secondary Endpoints
        - Effect Size Thresholds
        
        ### Data Collection Plan
        - Variables to Measure
        - Measurement Frequency
        - Data Quality Checks""",
        agent=statistical_specialist,
        expected_output="A detailed statistical design with power analysis and analysis plan."
    )

    develop_validation_protocol = Task(
        description=f"""Design validation and quality control protocols for the {topic} experiment. Your task includes:
        1. Developing validation tests
        2. Creating quality control measures
        3. Designing troubleshooting protocols
        4. Establishing acceptance criteria
        5. Planning replication strategy
        
        Present your protocol in this format:
        ## Validation Protocol
        
        ### Quality Control Measures
        - Pre-experiment Checks
        - During-experiment Monitoring
        - Post-experiment Validation
        
        ### Validation Tests
        - Positive Controls
        - Negative Controls
        - Internal Standards
        - Calibration Procedures
        
        ### Troubleshooting Protocol
        - Common Issues
        - Resolution Steps
        - Decision Trees
        
        ### Acceptance Criteria
        - Data Quality Metrics
        - Validation Thresholds
        - Quality Control Limits
        
        ### Replication Strategy
        - Technical Replicates
        - Biological Replicates
        - Independent Validation""",
        agent=validation_expert,
        expected_output="A comprehensive validation protocol with quality control measures and troubleshooting guides."
    )

    # Create your crew
    crew_kwargs = {
        "agents": [methodology_expert, statistical_specialist, validation_expert],
        "tasks": [analyze_and_formulate, design_statistical_approach, develop_validation_protocol],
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
    crew = create_experimental_design_crew(topic, keywords, **kwargs)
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
