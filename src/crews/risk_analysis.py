import io
from contextlib import redirect_stdout
from crewai import Agent, Task, Crew, Process
from crewai_tools import SerperDevTool, WebsiteSearchTool

CREW_DESCRIPTION = """
This crew specializes in conducting comprehensive risk analysis for specific research topics.
It consists of a Project Outline Analysis Agent, Risk Identification Agent, Risk Assessment Agent, 
Risk Mitigation Strategy Agent, and Risk Analysis Report Generator Agent.
These agents collaborate to analyze project components, identify potential risks, assess their impact and likelihood,
propose mitigation strategies, and compile a comprehensive risk analysis report.
The final outputs include project analysis, identified risks, risk assessments, mitigation strategies, 
and a complete risk analysis report in markdown format.
"""

def create_risk_analysis_crew(topic, keywords, **kwargs):
    # Set default values, but allow them to be overridden by kwargs
    selected_llm = kwargs.get('selected_llm', "gpt-4")
    temperature = kwargs.get('temperature', 0.1)  # Ensure temperature is obtained from kwargs
    use_memory = kwargs.get('use_memory', True)
    use_planning = kwargs.get('use_planning', True)
    process_type = kwargs.get('process_type', 'sequential')

    # Initialize tools
    serper_tool = SerperDevTool()
    website_search_tool = WebsiteSearchTool()

    # Define agents
    project_analysis_agent = Agent(
        role='Project Outline Analysis Agent',
        goal=f'Analyze the research topic "{topic}" and keywords "{keywords}" to extract relevant information',
        backstory=f"""You are an expert in project analysis, skilled at extracting key information from project outlines and identifying potential areas of risk. 
        Your task is to analyze {topic}, focusing on {keywords}.""",
        verbose=True,
        allow_delegation=True,
        tools=[serper_tool, website_search_tool],
        llm=selected_llm
    )

    risk_identification_agent = Agent(
        role='Risk Identification Agent',
        goal=f'Identify potential risks across different categories for the research topic "{topic}"',
        backstory=f"""You are a risk identification specialist, trained in spotting potential risks across various aspects of a project. 
        Your task is to identify risks related to {topic}, considering {keywords}.""",
        verbose=True,
        allow_delegation=True,
        tools=[serper_tool, website_search_tool],
        llm=selected_llm
    )

    risk_assessment_agent = Agent(
        role='Risk Assessment Agent',
        goal=f'Assess each identified risk for the research topic "{topic}" using established frameworks',
        backstory=f"""You are a risk assessment expert, skilled in evaluating the likelihood and impact of identified risks using established frameworks and tools. 
        Your task is to assess risks related to {topic}, focusing on {keywords}.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool, website_search_tool],
        llm=selected_llm
    )

    risk_mitigation_agent = Agent(
        role='Risk Mitigation Strategy Agent',
        goal=f'Propose strategies to mitigate or manage each risk identified for the research topic "{topic}"',
        backstory=f"""You are a risk mitigation strategist, experienced in developing effective measures to address and manage identified risks. 
        Your task is to propose mitigation strategies for risks related to {topic}, considering {keywords}.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool, website_search_tool],
        llm=selected_llm
    )

    report_generation_agent = Agent(
        role='Risk Analysis Report Generator Agent',
        goal=f'Compile findings into a comprehensive risk analysis report for the research topic "{topic}"',
        backstory=f"""You are a report generation specialist, skilled in creating clear and comprehensive risk analysis reports. 
        Your task is to compile a report on {topic}, emphasizing {keywords}.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool, website_search_tool],
        llm=selected_llm
    )

    # Define tasks
    project_analysis_task = Task(
        description=f"""Analyze the research topic "{topic}" and keywords "{keywords}" to extract relevant information. Identify key components, objectives, and stakeholders.""",
        agent=project_analysis_agent,
        expected_output=f"""
# Project Analysis for {topic}

## Overview
This document presents a comprehensive analysis of the research topic "{topic}", focusing on the keywords: {keywords}.

## Key Components
1. Component 1: [Description and relevance to {topic}]
2. Component 2: [Description and relevance to {topic}]

## Objectives
1. Objective 1: [Description and importance]
2. Objective 2: [Description and importance]

## Stakeholders
| Stakeholder | Role | Interest/Influence |
|-------------|------|---------------------|
| Stakeholder 1 | [Role description] | [Interest/Influence in the project] |

## Potential Risk Areas
[Identify areas of the project that might be susceptible to risks]

## Summary
[Provide a brief summary of the key findings from the project analysis]
        """
    )

    risk_identification_task = Task(
        description=f"""Identify potential risks across different categories based on the research topic "{topic}" and keywords "{keywords}". Consider various risk categories and project-specific considerations.""",
        agent=risk_identification_agent,
        expected_output=f"""
# Identified Risks for {topic}

## Overview
This document presents the identified risks for the research topic "{topic}", categorized and described with consideration to the keywords: {keywords}.

## Risk Categories
1. [Category 1, e.g., Technical Risks]
   - Risk 1.1: [Brief description]
   - Risk 1.2: [Brief description]
2. [Category 2, e.g., Operational Risks]
   - Risk 2.1: [Brief description]
   - Risk 2.2: [Brief description]

## Project-Specific Risks
1. Risk related to [specific keyword or aspect of {topic}]: [Description]
2. Risk related to [another specific keyword or aspect]: [Description]

## Potential Consequences
[For each identified risk, briefly describe potential consequences if the risk materializes]

## Risk Interactions
[Identify any potential interactions or dependencies between identified risks]

## Summary
[Provide a brief summary of the key risks identified and their significance to the project]
        """
    )

    risk_assessment_task = Task(
        description=f"""Assess each identified risk for the research topic "{topic}" using established risk assessment frameworks. Determine the likelihood and impact of each risk.""",
        agent=risk_assessment_agent,
        expected_output=f"""
# Risk Assessment for {topic}

## Overview
This document presents the assessment of identified risks for the research topic "{topic}", focusing on the keywords: {keywords}.

## Risk Assessment Matrix
| Risk | Likelihood | Impact | Risk Level |
|------|------------|--------|------------|
| Risk 1 | [Low/Medium/High] | [Low/Medium/High] | [Low/Medium/High] |

## Detailed Risk Assessments
1. Risk 1:
   - Likelihood: [Score and justification]
   - Impact: [Score and justification]
   - Overall Risk Level: [Calculation and interpretation]
   
[Repeat for each identified risk]

## Key Findings
[Summarize the most critical risks based on their assessment]

## Assumptions and Limitations
[State any assumptions made during the assessment and limitations of the analysis]

## Recommendations for Further Analysis
[Suggest areas where more detailed risk analysis might be beneficial]
        """
    )

    risk_mitigation_task = Task(
        description=f"""Propose strategies and actions to mitigate or manage each risk identified for the research topic "{topic}" based on its assessment. Consider the potential consequences and risk level when determining mitigation measures.""",
        agent=risk_mitigation_agent,
        expected_output=f"""
# Risk Mitigation Strategies for {topic}

## Overview
This document outlines mitigation strategies for the risks identified in the research topic "{topic}", with consideration to the keywords: {keywords}.

## Mitigation Strategies by Risk Level
1. High-Level Risks:
   - Risk 1: [Brief description]
     - Mitigation Strategy: [Detailed strategy]
     - Action Items: [Specific actions to implement the strategy]
     - Resources Required: [Estimate of resources needed]
     - Timeline: [Proposed timeline for implementation]

[Repeat for Medium and Low-Level Risks]

## Preventive Measures
[Describe any overarching preventive measures that could reduce the likelihood of multiple risks]

## Contingency Plans
[Outline contingency plans for the most critical risks]

## Monitoring and Review
[Propose a plan for ongoing monitoring of risks and review of mitigation strategies]

## Resource Allocation
[Suggest how resources should be allocated across different mitigation strategies]

## Summary and Recommendations
[Summarize key mitigation strategies and provide overall recommendations]
        """
    )

    report_generation_task = Task(
        description=f"""Compile the findings into a comprehensive risk analysis report for the research topic "{topic}", including the risk categories, considerations, assessments, and proposed mitigation measures.""",
        agent=report_generation_agent,
        expected_output=f"""
# Comprehensive Risk Analysis Report for {topic}

## Executive Summary
[Provide a brief overview of the key findings, most significant risks, and critical mitigation strategies]

## 1. Introduction
   1.1 Project Overview
   1.2 Objectives of the Risk Analysis
   1.3 Methodology

## 2. Project Analysis
   [Summarize key points from the project analysis task]

## 3. Identified Risks
   [Present the categorized list of identified risks]

## 4. Risk Assessment
   4.1 Assessment Methodology
   4.2 Risk Assessment Matrix
   4.3 Detailed Risk Assessments

## 5. Risk Mitigation Strategies
   5.1 High-Priority Risks and Mitigation Plans
   5.2 Medium-Priority Risks and Mitigation Plans
   5.3 Low-Priority Risks and Mitigation Plans
   5.4 Preventive Measures and Contingency Plans

## 6. Implementation Plan
   6.1 Timeline for Mitigation Strategies
   6.2 Resource Allocation
   6.3 Roles and Responsibilities

## 7. Monitoring and Review Process
   7.1 Risk Monitoring Plan
   7.2 Periodic Review Schedule
   7.3 Reporting Mechanisms

## 8. Conclusions and Recommendations
   [Summarize the key conclusions and provide overall recommendations]

## Appendices
   - Detailed Risk Register
   - Assessment Tools and Frameworks Used
   - Reference Materials

        """
    )

    # Create the crew
    crew_kwargs = {
        "agents": [project_analysis_agent, risk_identification_agent, risk_assessment_agent, risk_mitigation_agent, report_generation_agent],
        "tasks": [project_analysis_task, risk_identification_task, risk_assessment_task, risk_mitigation_task, report_generation_task],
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
    crew = create_risk_analysis_crew(topic, keywords, **kwargs)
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
    topic = "AI-powered autonomous vehicles"
    keywords = "safety protocols, regulatory compliance, machine learning algorithms"
    result = run_crew(topic, keywords)
    print(result)
