import io
from contextlib import redirect_stdout
from crewai import Agent, Task, Crew, Process
from crewai_tools import SerperDevTool, FileReadTool

CREW_DESCRIPTION = """
This crew specializes in identifying and analyzing funding opportunities for specific research topics.
It consists of a Funding Database Analyst, a Research-Funding Matcher, and a Compliance and Strategy Specialist who collaborate to find, evaluate, and strategize for relevant funding opportunities.
The final outputs provide structured data on funding opportunities, their alignment with the research topic, and application strategies in a Quarto-compatible markdown format.
"""
crew_name = "funding_finder"

def create_markdown_table(headers, rows):
    """Create a markdown table from headers and rows."""
    table = "| " + " | ".join(headers) + " |\n"
    table += "| " + " | ".join(["---" for _ in headers]) + " |\n"
    for row in rows:
        table += "| " + " | ".join(row) + " |\n"
    return table

def create_funding_finders_crew(topic, keywords, **kwargs):
    # Set default values, but allow them to be overridden by kwargs
    selected_llm = kwargs.get('selected_llm', "gpt-4o-mini")
    temperature = kwargs.get('temperature', 0.1)  # Ensure temperature is obtained from kwargs
    use_memory = kwargs.get('use_memory', True)
    use_planning = kwargs.get('use_planning', True)
    process_type = kwargs.get('process_type', 'sequential')

    # Initialize tools
    serper_tool = SerperDevTool()
    file_read_tool = FileReadTool()

    # Define agents
    funding_analyst = Agent(
        role='Funding Database Analyst',
        goal=f'Identify funding opportunities specifically tailored to research in {topic}',
        backstory=f"You are an expert in navigating funding databases for {topic}. Your deep understanding of this field allows you to quickly identify the most relevant opportunities that align with the keywords: {keywords}.",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool],
        llm=selected_llm
    )

    matcher = Agent(
        role='Research-Funding Matcher',
        goal=f'Analyze and match funding opportunities to the specific needs of {topic} projects',
        backstory=f"You have extensive knowledge of {topic} and understand how it relates to various funding priorities. Your expertise lies in aligning research projects focusing on {keywords} with the most suitable funding opportunities.",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool],
        llm=selected_llm
    )

    strategist = Agent(
        role='Compliance and Strategy Specialist',
        goal=f'Develop tailored funding strategies for {topic} projects',
        backstory=f"You are a master strategist with specific expertise in {topic} funding landscapes. Your knowledge of grant regulations and application processes in this field helps researchers navigate the complexities of securing funding for projects related to {keywords}.",
        verbose=True,
        allow_delegation=False,
        tools=[file_read_tool],
        llm=selected_llm
    )

    # Define tasks
    identify_funding_opportunities = Task(
        description=f"""Conduct a comprehensive search for funding opportunities specifically related to {topic}. 
        Focus on grants that explicitly mention or are relevant to the keywords: {keywords}. 
        Provide a list of AT LEAST 7 highly relevant funding opportunities, including the funder name, grant amount, application deadline, and specific relevance to {topic}.""",
        agent=funding_analyst,
        expected_output=f"""
# Funding Opportunities for {topic}

## Overview
This document presents a comprehensive list of funding opportunities relevant to research in {topic}, with a focus on the keywords: {keywords}.

## Opportunities Table
{{create_markdown_table(
    ["Funder", "Program", "Amount", "Deadline", "Link"],
    [
        ["Example Funder", "Research Grant", "$100,000", "2024-12-31", "[Details](https://example.com)"],
        # Add more rows as needed
    ]
)}}

## Detailed Descriptions

{{for opportunity in opportunities}}
### {{opportunity.name}}

- **Amount:** {{opportunity.amount}}
- **Deadline:** {{opportunity.deadline}}
- **Relevance to {topic}:** {{opportunity.relevance}}
- **Alignment with keywords:**
  {{for keyword in opportunity.aligned_keywords}}
  - {{keyword}}
  {{endfor}}
- **Eligibility Criteria:** {{opportunity.eligibility}}
- **[More Information]({{opportunity.link}})**

{{endfor}}
        """
    )

    analyze_opportunity_alignment = Task(
        description=f"""Analyze the identified funding opportunities in the context of {topic}. 
        Evaluate how well each opportunity aligns with the specific aspects of research indicated by the keywords: {keywords}. 
        Provide a detailed matching analysis for each opportunity.""",
        agent=matcher,
        expected_output=f"""
# Funding Opportunity Alignment Analysis for {topic}

## Overview
This document provides a detailed analysis of how well each identified funding opportunity aligns with research in {topic}, particularly focusing on the keywords: {keywords}.

## Alignment Analysis

{{for opportunity in opportunities}}
### {{opportunity.name}}

1. **Alignment Score:** {{opportunity.alignment_score}}/10

2. **Key Alignment Points:**
   {{for point in opportunity.alignment_points}}
   - {{point}}
   {{endfor}}

3. **Potential Challenges:**
   {{for challenge in opportunity.challenges}}
   - {{challenge}}
   {{endfor}}

4. **Suggested Approach:**
   {{opportunity.suggested_approach}}

{{endfor}}
        """
    )

    develop_application_strategy = Task(
        description=f"""Develop a strategic approach for applying to the identified grants, specifically tailored to {topic}. 
        Create a timeline, emphasizing key points related to {keywords} in the applications. 
        Address any potential compliance issues specific to {topic} research. 
        Provide a prioritized list of opportunities to pursue, with justifications based on their relevance to {topic}.""",
        agent=strategist,
        expected_output=f"""
# Funding Application Strategy for {topic}

## Overview
This document outlines a strategic plan for applying to funding opportunities related to {topic}, with a focus on the keywords: {keywords}.

## Prioritized Opportunities

1. {{opportunity1.name}}
   - Justification: {{opportunity1.justification}}
2. {{opportunity2.name}}
   - Justification: {{opportunity2.justification}}
3. {{opportunity3.name}}
   - Justification: {{opportunity3.justification}}

## Application Timeline

{{create_markdown_table(
    ["Date", "Task", "Associated Opportunity"],
    [
        ["2024-01-15", "Begin drafting proposal for Opportunity 1", "Opportunity 1"],
        ["2024-02-01", "Submit intent to apply for Opportunity 2", "Opportunity 2"],
        # Add more rows as needed
    ]
)}}

## Key Points to Emphasize

{{for opportunity in top_opportunities}}
### {{opportunity.name}}
{{for point in opportunity.key_points}}
- {{point}}
{{endfor}}

{{endfor}}

## Potential Compliance Issues

{{for issue in compliance_issues}}
- {{issue}}
{{endfor}}

## Next Steps

1. {{step1}}
2. {{step2}}
3. {{step3}}
4. {{step4}}
5. {{step5}}
        """
    )

    # Create your crew
    crew_kwargs = {
        "agents": [funding_analyst, matcher, strategist],
        "tasks": [identify_funding_opportunities, analyze_opportunity_alignment, develop_application_strategy],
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
    crew = create_funding_finders_crew(topic, keywords, **kwargs)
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
