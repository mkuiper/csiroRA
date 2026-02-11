from typing import Type
from crewai.tools import BaseTool
from pydantic import BaseModel, Field
import requests

class UniProtToolInput(BaseModel):
    """Input schema for UniProtTool."""
    query: str = Field(..., description="Gene name or UniProt ID to search for")

class UniProtTool(BaseTool):
    name: str = "UniProt Tool"
    description: str = """
    Tool for querying UniProt database to get protein information.
    Input should be a gene name or UniProt ID.
    Returns protein information in JSON format.
    """
    args_schema: Type[BaseModel] = UniProtToolInput

    def _run(self, query: str) -> str:
        """Query UniProt database"""
        base_url = "https://rest.uniprot.org/uniprotkb/search"
        
        params = {
            "query": query,
            "format": "json",
            "size": 1
        }
        
        try:
            response = requests.get(base_url, params=params)
            response.raise_for_status()
            data = response.json()
            
            if not data.get("results"):
                return f"No results found for query: {query}"
            
            result = data["results"][0]
            
            # Extract relevant information more safely
            info = {
                "entry_id": result.get("primaryAccession", ""),
                "protein_name": (
                    result.get("proteinDescription", {})
                    .get("recommendedName", {})
                    .get("fullName", {})
                    .get("value", "Unknown")
                ),
                "gene_names": [
                    gene.get("value", "Unknown") 
                    for gene in result.get("genes", [])
                    if isinstance(gene, dict)
                ],
                "organism": (
                    result.get("organism", {})
                    .get("scientificName", "Unknown")
                ),
                "function": [
                    text.get("value", "Unknown")
                    for comment in result.get("comments", [])
                    if comment.get("commentType") == "FUNCTION"
                    for text in comment.get("texts", [])
                    if isinstance(text, dict)
                ],
                "subcellular_location": [
                    text.get("value", "Unknown")
                    for comment in result.get("comments", [])
                    if comment.get("commentType") == "SUBCELLULAR LOCATION"
                    for text in comment.get("texts", [])
                    if isinstance(text, dict)
                ],
                "go_terms": [
                    {
                        "id": go.get("id", ""),
                        "term": go.get("properties", {}).get("term", "Unknown")
                    }
                    for go in result.get("uniProtKBCrossReferences", [])
                    if go.get("database") == "GO"
                ]
            }
            
            # Clean up empty lists and unknown values
            for key, value in info.items():
                if isinstance(value, list) and not value:
                    info[key] = ["No information available"]
                elif isinstance(value, str) and not value:
                    info[key] = "No information available"
            
            return str(info)
                
        except requests.exceptions.RequestException as e:
            return f"Error querying UniProt: {str(e)}"
        except Exception as e:
            return f"Error processing UniProt data: {str(e)}"