import io
from contextlib import redirect_stdout
from crewai import Agent, Task, Crew, Process
from crewai_tools import SerperDevTool, WebsiteSearchTool
from pydantic import BaseModel, Field
from typing import List

CREW_DESCRIPTION = """
This crew specializes in generating new molecules based on a given parent molecule and desired modifications.
It consists of a Prompt Engineer Agent and a Molecular Generator Agent.
These agents collaborate to craft effective prompts for molecular modifications and generate new child molecules.
The final output includes a set of prompts for molecule generation and a list of generated child molecules in SMILES format.
This crew's design is inspired by the work of Bhattacharya et al. (2024) on using large language models for molecular design.
"""

class MoleculeGenerationPrompt(BaseModel):
    prompt: str
    target_modification: str

class GeneratedMolecule(BaseModel):
    smiles: str
    parent_smiles: str
    applied_modifications: List[str]

class MoleculeGenerationReport(BaseModel):
    parent_smiles: str
    keywords: List[str]
    generated_prompts: List[MoleculeGenerationPrompt]
    generated_molecules: List[GeneratedMolecule]

def create_molecule_generation_crew(parent_smiles, keywords, **kwargs):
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
    prompt_engineer_agent = Agent(
        role='Prompt Engineer Agent',
        goal=f'Craft effective prompts for molecule generation based on parent SMILES: {parent_smiles} and keywords: {keywords}',
        backstory=f"""You are a highly skilled prompt engineer specializing in molecular generation tasks. 
        Your task is to generate prompts that clearly specify the desired modifications to the parent molecule with SMILES: {parent_smiles}, 
        focusing on keywords: {keywords}.""",
        verbose=True,
        allow_delegation=True,
        tools=[serper_tool, website_search_tool],
        llm=selected_llm
    )

    molecular_generator_agent = Agent(
        role='Molecular Generator Agent',
        goal=f'Generate new child molecules based on parent SMILES: {parent_smiles} and provided prompts',
        backstory=f"""You are an expert in generating new molecules based on a parent SMILES and a set of prompts. 
        Your task is to create a diverse set of child molecules that adhere to the specified modifications for the parent molecule: {parent_smiles}.""",
        verbose=True,
        allow_delegation=False,
        tools=[serper_tool, website_search_tool],
        llm=selected_llm
    )

    # Define tasks
    prompt_engineering_task = Task(
        description=f"""Craft effective prompts for molecule generation based on parent SMILES: {parent_smiles} and keywords: {keywords}. 
        Generate prompts that clearly specify the desired modifications to the parent molecule, such as incorporating EDGs, EWGs, or making specific structural changes.""",
        agent=prompt_engineer_agent,
        expected_output=f"""
# Molecule Generation Prompts

Parent SMILES: {parent_smiles}
Keywords: {', '.join(keywords)}

## Generated Prompts

{{#each prompts}}
### Prompt {{@index+1}}
- **Target Modification**: {{target_modification}}
- **Prompt**: {{prompt}}

{{/each}}
        """,
        output_json=List[MoleculeGenerationPrompt]
    )

    molecule_generation_task = Task(
        description=f"""Generate new child molecules based on the parent SMILES: {parent_smiles} and the prompts provided by the Prompt Engineer. 
        Create a diverse set of child molecules that adhere to the specified modifications.""",
        agent=molecular_generator_agent,
        expected_output=f"""
# Generated Molecules

Parent SMILES: {parent_smiles}

## Child Molecules

{{#each molecules}}
### Molecule {{@index+1}}
- **SMILES**: {{smiles}}
- **Applied Modifications**:
  {{#each applied_modifications}}
  - {{this}}
  {{/each}}

{{/each}}
        """,
        output_json=List[GeneratedMolecule]
    )

    # Create the crew
    crew_kwargs = {
        "agents": [prompt_engineer_agent, molecular_generator_agent],
        "tasks": [prompt_engineering_task, molecule_generation_task],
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

def run_crew(parent_smiles, keywords, **kwargs):
    crew = create_molecule_generation_crew(parent_smiles, keywords, **kwargs)
    try:
        # Capture stdout
        f = io.StringIO()
        with redirect_stdout(f):
            result = crew.kickoff()
        
        # Get the captured output
        terminal_output = f.getvalue()
        
        # Process the results
        prompts = result.tasks_output[0].output_json
        molecules = result.tasks_output[1].output_json
        
        report = MoleculeGenerationReport(
            parent_smiles=parent_smiles,
            keywords=keywords,
            generated_prompts=prompts,
            generated_molecules=molecules
        )
        
        output = {
            "input_parameters": {
                "parent_smiles": parent_smiles,
                "keywords": keywords,
                **kwargs
            },
            "raw_output": result.raw,
            "structured_output": report.dict(),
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
    parent_smiles = "CC(=O)OC1=CC=CC=C1C(=O)O"
    keywords = ["EDG", "EWG", "solubility"]
    result = run_crew(parent_smiles, keywords)
    print(result)
