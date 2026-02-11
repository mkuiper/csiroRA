import os
from crewai import Agent, Task, Crew, Process
from crewai_tools import SerperDevTool, FileWriterTool, FileReadTool, WebsiteSearchTool, GithubSearchTool
import re
import time
from typing import List, Dict, Optional
import io
from contextlib import redirect_stdout


CREW_DESCRIPTION = """
This crew specializes in creating effective science communication content for diverse audiences.
It consists of a research analyst who gathers and validates scientific information, a communications
strategist who develops the content strategy, a science writer who creates engaging content, and
a content optimizer who adapts the content for different platforms and audiences.
The crew produces comprehensive, accurate, and engaging science communication materials with
supporting references and platform-specific variations.
"""

crew_name="science_communication"

def extract_links_from_text(text: str):
    """Extract URLs from text using regex pattern."""
    url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
    return re.findall(url_pattern, text)

def create_science_communications_crew(topic, keywords, **kwargs):
    # Set default values, but allow them to be overridden by kwargs
    selected_llm = kwargs.get('selected_llm', "gpt-4o-mini")
    use_memory = kwargs.get('use_memory', True)
    use_planning = kwargs.get('use_planning', True)
    process_type = kwargs.get('process_type', 'sequential')
    temperature = kwargs.get('temperature', 0.7)

    # Convert string LLM identifier to actual LLM instance if needed
    if isinstance(selected_llm, str):
        from src.utils.llm_models import get_llm_from_identifier
        try:
            selected_llm = get_llm_from_identifier(selected_llm, temperature=temperature)
        except Exception as e:
            raise Exception(f"Failed to initialize LLM: {str(e)}")

    # Validate that we have a proper LLM instance
    if not hasattr(selected_llm, 'predict') and not hasattr(selected_llm, 'complete'):
        raise Exception(f"Invalid LLM configuration: {selected_llm}")

    # Initialize tools
    serper_tool = SerperDevTool()
    file_writer = FileWriterTool()
    file_reader = FileReadTool()
    website_tool = WebsiteSearchTool()

    # Define agents
    research_analyst = Agent(
        role='Science Research Analyst',
        goal=f'Research and validate scientific information about {topic}, focusing on {keywords}',
        backstory="""You are an experienced science researcher with a keen eye for credible sources
                    and the ability to translate complex scientific concepts into accessible information.
                    You excel at finding and validating scientific information from reliable sources.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool, file_reader],
        llm=selected_llm
    )

    communications_strategist = Agent(
        role='Communications Strategist',
        goal=f'Develop effective communication strategy for {topic} across different platforms',
        backstory="""You are a strategic communications expert specialized in science outreach.
                    You excel at identifying target audiences and crafting messaging strategies
                    that effectively communicate complex scientific concepts.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool],
        llm=selected_llm
    )

    science_writer = Agent(
        role='Science Writer',
        goal=f'Create engaging and accurate content about {topic} for identified audiences',
        backstory="""You are a skilled science writer with experience in creating compelling
                    narratives around scientific topics. You excel at making complex concepts
                    accessible while maintaining scientific accuracy.""",
        verbose=True,
        allow_delegation=False,
        tools=[file_writer],
        llm=selected_llm
    )

    content_optimizer = Agent(
        role='Content Optimization Specialist',
        goal=f'Adapt and optimize content about {topic} for different platforms and audiences',
        backstory="""You are a content optimization expert specialized in adapting scientific
                    content for various platforms and audiences. You excel at maintaining message
                    integrity while optimizing for different formats and channels.""",
        verbose=True,
        allow_delegation=False,
        tools=[file_writer],
        llm=selected_llm
    )

    # Add new Fact-Checking Agent
    fact_checker = Agent(
        role='Scientific Fact-Checker',
        goal=f'Verify all facts, citations, and links related to {topic}',
        backstory="""You are a meticulous fact-checker with extensive experience in scientific 
                    verification. You excel at validating scientific claims, checking references,
                    and ensuring the accuracy of all content. You have a deep understanding of 
                    scientific literature and fact-checking methodologies.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool, website_tool, file_reader],
        llm=selected_llm
    )

    # Define tasks
    research_task = Task(
        description=f"""Research and analyze {topic}, focusing on {keywords}. Your task includes:
        1. Finding credible scientific sources and publications
        2. Identifying key experts and institutions
        3. Gathering relevant statistics and data
        4. Validating scientific claims and findings
        5. Compiling a research summary with citations
        
        Present your findings in this format:
        ## Research Summary
        
        ### Key Scientific Findings
        [List major findings with citations]
        
        ### Expert Perspectives
        [List relevant expert quotes and viewpoints]
        
        ### Supporting Data
        [Present relevant statistics and data]
        
        ### Source Validation
        [Credibility assessment of key sources]""",
        agent=research_analyst,
        expected_output="A comprehensive research summary with validated sources and citations."
    )

    strategy_task = Task(
        description=f"""Develop a communications strategy for {topic}, considering {keywords}. Include:
        1. Target audience analysis
        2. Key message development
        3. Platform selection and rationale
        4. Content tone and style guidelines
        5. Success metrics
        
        Present your strategy in this format:
        ## Communications Strategy
        
        ### Target Audiences
        [Detailed audience profiles]
        
        ### Key Messages
        [Core messages for each audience]
        
        ### Platform Strategy
        [Platform-specific approaches]
        
        ### Content Guidelines
        [Tone, style, and formatting guidelines]
        
        ### Measurement Plan
        [Success metrics and KPIs]""",
        agent=communications_strategist,
        expected_output="A detailed communications strategy document."
    )

    writing_task = Task(
        description=f"""Create engaging content about {topic} based on the research and strategy. Develop:
        1. Main article (1500-2000 words)
        2. Executive summary (250 words)
        3. Key talking points
        4. FAQ section
        
        Format the content as:
        ## Main Article
        [Full article with subheadings]
        
        ## Executive Summary
        [Concise overview]
        
        ## Key Talking Points
        [Bulleted list of main points]
        
        ## FAQ
        [Question and answer format]""",
        agent=science_writer,
        expected_output="A complete set of core content pieces."
    )

    optimization_task = Task(
        description=f"""Adapt the core content about {topic} for different platforms:
        1. Social media posts (Twitter, LinkedIn, Instagram)
        2. Blog post version
        3. Press release
        4. Newsletter version
        
        Format as:
        ## Social Media Content
        [Platform-specific posts]
        
        ## Blog Post
        [Optimized blog format]
        
        ## Press Release
        [Standard press release format]
        
        ## Newsletter
        [Email newsletter format]""",
        agent=content_optimizer,
        expected_output="Platform-optimized content versions."
    )
    # Add new Verification Task after initial research
    verification_task = Task(
        description=f"""Verify all research findings and citations for {topic}. Your task includes:
        1. Checking every citation and link for:
           - Accessibility (working links)
           - Currency (publication dates)
           - Credibility (source reputation)
        2. Cross-referencing claims with multiple sources
        3. Validating expert quotes and affiliations
        4. Verifying statistics and data points
        5. Creating a verification report
        
        Present your verification in this format:
        ## Verification Report
        
        ### Validated Citations
        [List each citation with verification status]
        - Citation: [Full citation]
        - Link Status: [Working/Broken]
        - Last Accessed: [Date]
        - Verification Notes: [Details of cross-references]

        ### Link Catalog
        For each link, provide the following format:
        - URL: [Full URL]
        - Title: [Content Title]
        - Description: [Brief description]
        
        #### Primary Sources
        [List each primary source with URL, title, and description]
        
        #### Expert Sources
        [List each expert source with URL, title, and description]
        
        #### Supporting Sources
        [List each supporting source with URL, title, and description]
        
        #### Data Sources
        [List each data source with URL, title, and description]
        
        #### Invalid Links
        [List each invalid/broken link with URL and issue description]

        ### Expert Verification
        [List each expert quoted]
        - Name: [Expert name]
        - Affiliation: [Verified current affiliation]
        - Quote Verification: [Source and context]
        
        ### Data Verification
        [List each statistic/data point]
        - Claim: [Specific claim]
        - Source: [Original source]
        - Cross-References: [Additional supporting sources]
        - Verification Status: [Verified/Modified/Removed]
        
        ### Fact-Checking Notes
        [Detailed notes on verification process]
        
        ### Required Corrections
        [List any needed corrections or updates]""",
        agent=fact_checker,
        expected_output="A comprehensive verification report with validated sources and required corrections."
    )

    # Add Final Review Task before content optimization
    final_review_task = Task(
        description=f"""Conduct final accuracy review of all content for {topic}. Ensure:
        1. All corrections from verification report are implemented
        2. All links are functional
        3. All citations are properly formatted
        4. All expert quotes are accurate
        5. All statistics are current and verified
        6. Scientific terminology is used correctly
        
        Present your review in this format:
        ## Final Review Report
        
        ### Content Accuracy Check
        [Section-by-section review]
        
        ### Citation Check
        [Final citation verification]
        
        ### Terminology Review
        [Scientific term usage review]
        
        ### Final Recommendations
        [Any final adjustments needed]""",
        agent=fact_checker,
        expected_output="A final review report confirming accuracy of all content."
    )




    # Create crew
    crew_kwargs = {
        "agents": [research_analyst, communications_strategist, science_writer, content_optimizer, fact_checker],
        "tasks": [research_task, verification_task, strategy_task, writing_task, final_review_task, optimization_task],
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
    crew = create_science_communications_crew(topic, keywords, **kwargs)
    start_time = time.time()
    
    try:
        # Capture stdout
        f = io.StringIO()
        with redirect_stdout(f):
            result = crew.kickoff()
        
        # Get the captured output and calculate time
        terminal_output = f.getvalue()
        execution_time = time.time() - start_time
        
        output = {
            "input_parameters": {
                "crew": crew_name,
                "topic": topic,
                "keywords": keywords,
                **kwargs
            },
            "raw_output": result.raw,
            "link_catalog": {
                "primary_sources": [],
                "expert_sources": [],
                "supporting_sources": [],
                "data_sources": [],
                "invalid_links": []
            },
            "token_usage": result.token_usage,
            "tasks_output": [
                {
                    "description": task_output.description,
                    "raw": task_output.raw
                }
                for task_output in result.tasks_output
            ],
            "terminal_output": terminal_output,
            "execution_time": {
                "seconds": execution_time,
                "formatted": f"{int(execution_time // 60)}m {int(execution_time % 60)}s"
            }
        }
        
        # Extract links from verification task if present
        for task_output in result.tasks_output:
            if "Verification Report" in task_output.raw:
                content = task_output.raw
                for source_type in ["Primary Sources", "Expert Sources", "Supporting Sources", "Data Sources", "Invalid Links"]:
                    key = source_type.lower().replace(" ", "_")
                    if source_type in content:
                        section = content.split(source_type)[1].split("###")[0]
                        output["link_catalog"][key] = extract_links_from_text(section)
        
        return output
        
    except Exception as e:
        return {
            "error": f"An error occurred during crew execution: {str(e)}",
            "terminal_output": f.getvalue() if 'f' in locals() else "",
            "execution_time": {
                "seconds": time.time() - start_time,
                "formatted": f"{int((time.time() - start_time) // 60)}m {int((time.time() - start_time) % 60)}s"
            }
        }
