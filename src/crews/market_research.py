import io
from contextlib import redirect_stdout
from crewai import Agent, Task, Crew, Process
from crewai_tools import SerperDevTool, WebsiteSearchTool

CREW_DESCRIPTION = """
The Market Research Crew specializes in identifying and analyzing potential 
clients and market opportunities in specified research areas. The crew begins 
with comprehensive background research to establish a strong foundation, then 
conducts detailed market analysis and client profiling. This approach ensures 
recommendations are grounded in thorough understanding of the technology, 
industry context, and market dynamics.
"""

crew_name = "market_research"

def create_market_research_crew(topic, keywords, **kwargs):
    # Set default values, but allow them to be overridden by kwargs
    selected_llm = kwargs.get('selected_llm', "gpt-4o-mini")
    temperature = kwargs.get('temperature', 0.1)
    use_memory = kwargs.get('use_memory', True)
    use_planning = kwargs.get('use_planning', True)
    process_type = kwargs.get('process_type', 'sequential')

    # Initialize tools
    serper_tool = SerperDevTool()
    website_search_tool = WebsiteSearchTool()

    # Define all agents
    technology_analyst = Agent(
        role='Technology Research Analyst',
        goal=f'Research and analyze the technical landscape and applications of {topic}',
        backstory="""You are an expert technology analyst who excels at understanding technical domains
        and their practical applications. You have a keen eye for identifying how technologies can solve
        real-world problems.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool, website_search_tool],
        llm=selected_llm
    )

    industry_analyst = Agent(
        role='Industry Context Analyst',
        goal=f'Analyze industry context, regulations, and adoption patterns for {topic}',
        backstory="""You are an experienced industry analyst who understands sector-specific dynamics,
        regulatory environments, and technology adoption patterns across different industries.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool, website_search_tool],
        llm=selected_llm
    )

    market_analyst = Agent(
        role='Market Research Analyst',
        goal=f'Analyze market landscape and identify potential client segments for {topic}',
        backstory="""You are an expert market analyst specialized in research commercialization.
        You excel at identifying market opportunities and understanding client needs in specialized fields.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool, website_search_tool],
        llm=selected_llm
    )

    client_profiler = Agent(
        role='Client Intelligence Specialist',
        goal=f'Research and profile potential client organizations for {topic}',
        backstory="""You are a skilled business intelligence analyst who excels at 
        profiling organizations and understanding their research needs and buying patterns.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool, website_search_tool],
        llm=selected_llm
    )

    opportunity_analyst = Agent(
        role='Opportunity Assessment Specialist',
        goal=f'Evaluate and prioritize client opportunities for {topic}',
        backstory="""You are an experienced business development specialist who excels at 
        evaluating opportunities and creating engagement strategies.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool, website_search_tool],
        llm=selected_llm
    )

    # Define all tasks
    analyze_technology = Task(
	description=f"""Conduct comprehensive technical analysis of {topic}, focusing on {keywords}. Your task includes:
	1. Analyzing the core technology and its capabilities
	2. Identifying key applications and use cases
	3. Assessing technical maturity and readiness
	4. Evaluating competitive technologies
	
	Present your analysis in this format:
	
	# Technical Analysis Report
	
	## Core Technology
	- Description: [Detailed description]
	- Key Capabilities:
	  * [Capability 1]
	  * [Capability 2]
	- Technical Specifications:
	  * [Spec 1]: [Description]
	  * [Spec 2]: [Description]
	
	## Applications and Use Cases
	### Application 1
	- Description: [Details]
	- Use Cases:
	  * [Use case 1]
	  * [Use case 2]
	- Market Readiness: [Assessment]
	
	## Technology Readiness
	- Current Stage: [Stage description]
	- Maturity Assessment: [Details]
	- Implementation Requirements:
	  * [Requirement 1]
	  * [Requirement 2]
	
	## Competitive Analysis
	### Competing Technology 1
	- Description: [Brief description]
	- Strengths: [List of strengths]
	- Weaknesses: [List of weaknesses]
	- Market Position: [Description]
	
	## Sources
	1. [Source title 1](URL)
	2. [Source title 2](URL)
	""",
	agent=technology_analyst,
	expected_output="A comprehensive technical analysis in structured markdown format."
    )

    analyze_industry = Task(
        description=f"""Analyze industry context and dynamics for {topic}, focusing on {keywords}. Your task includes:
        1. Analyzing relevant industry sectors
        2. Identifying regulatory requirements and standards
        3. Studying adoption patterns and barriers
        4. Assessing industry-specific needs
        
        Present your analysis in this format:
        
        # Industry Analysis Report
        
        ## Industry Sectors
        ### Sector 1
        - Name: [Sector name]
        - Description: [Sector description]
        - Market Size: [Size estimation with source]
        - Growth Rate: [Growth rate with source]
        - Key Players:
          * [Company 1]: [Brief profile]
          * [Company 2]: [Brief profile]
        
        ## Regulatory Landscape
        ### Key Regulations
        1. [Regulation name]
           - Jurisdiction: [Applicable region]
           - Description: [Brief description]
           - Impact: [Impact on technology/market]
        
        ### Industry Standards
        1. [Standard name]
           - Standards Body: [Organization]
           - Description: [Brief description]
           - Status: [Current status]
        
        ## Adoption Analysis
        - Current Adoption Rate: [Rate with source]
        
        ### Adoption Barriers
        1. [Barrier 1]
           - Impact: High/Medium/Low
           - Mitigation: [Possible solutions]
        
        ### Success Cases
        1. [Company name]
           - Description: [Case description]
           - Key Outcomes: [Results and impacts]
        
        ## Sources
        1. [Source title 1](URL)
        2. [Source title 2](URL)
        """,
        agent=industry_analyst,
        expected_output="A detailed industry analysis in structured markdown format."
    )

    analyze_market = Task(
        description=f"""Using the technical and industry analysis, analyze the market landscape for {topic}. Your task includes:
        1. Identifying key market segments and their characteristics
        2. Analyzing market trends and needs
        3. Mapping the competitive landscape
        4. Identifying market gaps and opportunities
        
        Present your analysis in this format:
        
        # Market Analysis Report
        
        ## Market Segments
        ### Segment 1
        - Name: [Segment name]
        - Size: [Market size with source]
        - Growth Rate: [Growth rate with source]
        - Characteristics:
          * [Characteristic 1]
          * [Characteristic 2]
        - Key Players:
          * [Company 1]: [Market position]
          * [Company 2]: [Market position]
        
        ## Market Trends
        ### Trend 1
        - Description: [Trend description]
        - Impact: High/Medium/Low
        - Timeline: [Expected timeline]
        - Supporting Evidence:
          * [Evidence 1]
          * [Evidence 2]
        
        ## Competitive Landscape
        ### Market Leaders
        1. [Company name]
           - Strengths: [List of strengths]
           - Weaknesses: [List of weaknesses]
           - Market Position: [Description]
        
        ### Emerging Players
        1. [Company name]
           - Unique Value: [Value proposition]
           - Target Market: [Description]
        
        ## Sources
        1. [Source title 1](URL)
        2. [Source title 2](URL)
        """,
        agent=market_analyst,
        expected_output="A comprehensive market analysis in structured markdown format."
    )

    profile_clients = Task(
        description=f"""Based on previous analyses, research and profile potential client organizations. Your task includes:
        1. Identifying potential client organizations
        2. Analyzing their research needs and challenges
        3. Assessing their current solutions and gaps
        4. Creating detailed client profiles
        
        Present your findings in this format:
        
        # Client Profiling Report
        
        ## Priority Clients
        ### [Organization Name 1]
        - Industry Sector: [Primary sector]
        - Company Info:
          * Website: [URL]
          * Location: [Headquarters]
          * Size: [Employee count range]
          * Revenue: [If public]
        
        #### Research Needs
        1. [Need 1]
           - Priority: High/Medium/Low
           - Current Solution: [Description]
           - Gap: [Pain point]
        
        #### Key Contacts
        1. [Contact Name]
           - Role: [Position]
           - Department: [Relevant department]
        
        #### Recent Developments
        1. [Date]: [Development description]
        
        #### Engagement Readiness
        - Score: [1-5]
        - Rationale: [Explanation]
        - Best Timing: [When to engage]
        
        ## Client Categories
        ### [Category Name]
        - Description: [Category description]
        - Common Characteristics:
          * [Characteristic 1]
          * [Characteristic 2]
        - Members:
          * [Organization 1]: [Key differentiator]
          * [Organization 2]: [Key differentiator]
        
        ## Sources
        1. [Source title 1](URL)
        2. [Source title 2](URL)
        """,
        agent=client_profiler,
        expected_output="Detailed, structured profiles of potential client organizations with verifiable sources."
    )

    assess_opportunities = Task(
        description=f"""Evaluate and prioritize client opportunities based on all previous analyses. Your task includes:
        1. Ranking potential clients by opportunity value
        2. Developing engagement strategies
        3. Creating action plans for top opportunities
        4. Identifying potential barriers and solutions
        
        Present your assessment in this format:
        
        # Opportunity Assessment Report
        
        ## Priority Opportunities
        ### Tier 1 Opportunities
        1. [Client Name]
           - Opportunity Score: [0-100]
           - Potential Value: [Estimated range]
           - Rationale:
             * [Factor 1]: [Evidence]
             * [Factor 2]: [Evidence]
           - Time Sensitivity:
             * Urgency: High/Medium/Low
             * Window: [Timeframe]
             * Reasoning: [Explanation]
        
        ## Engagement Strategies
        ### [Client Name]
        #### Value Proposition
        - Key Benefits:
          * [Benefit 1]
          * [Benefit 2]
        - ROI Metrics:
          * [Metric 1]
          * [Metric 2]
        
        #### Engagement Approach
        - Primary Channel: [Preferred method]
        - Key Stakeholders:
          * [Name]: [Role] - [Approach]
        - Key Messages:
          1. [Message 1]
          2. [Message 2]
        
        #### Action Plan
        1. Immediate Actions
           - [Step 1]: [Timeline]
           - [Step 2]: [Timeline]
        
        2. Milestones
           - [Milestone 1]: [Target date]
           - [Milestone 2]: [Target date]
        
        ## Risk Assessment
        ### Identified Risks
        1. [Risk 1]
           - Probability: High/Medium/Low
           - Impact: High/Medium/Low
           - Mitigation: [Strategy]
           - Contingency: [Backup plan]
        
        ## Sources
        1. [Source title 1](URL)
        2. [Source title 2](URL)
        """,
        agent=opportunity_analyst,
        expected_output="Structured and detailed opportunity assessment with engagement strategies and action plans."
    )

    # Create your crew
    crew_kwargs = {
        "agents": [
            technology_analyst,
            industry_analyst,
            market_analyst,
            client_profiler,
            opportunity_analyst
        ],
        "tasks": [
            analyze_technology,
            analyze_industry,
            analyze_market,
            profile_clients,
            assess_opportunities
        ],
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
    crew = create_market_research_crew(topic, keywords, **kwargs)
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
            "raw_output": result.raw,
            "token_usage": result.token_usage,
            "tasks_output": [],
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

if __name__ == "__main__":
    # Example usage
    topic = "AI-powered drug discovery"
    keywords = ["machine learning", "pharmaceutical research", "drug development"]
    
    try:
        result = run_crew(
            topic=topic,
            keywords=keywords,
            selected_llm="gpt-4o-mini",
            process_type="sequential",
            use_memory=True,
            use_planning=True
        )
        print(result)
    except Exception as e:
        print(f"Error running crew: {str(e)}")

