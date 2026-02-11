# src/utils/ollama_helper.py

import os
import requests
from typing import Optional

class OllamaConfig:
    """Helper class to manage Ollama configuration and model details"""
    
    DEFAULT_BASE_URL = "http://localhost:11434"
    
    @staticmethod
    def get_base_url() -> str:
        """Get the current Ollama API base URL"""
        return os.getenv("OLLAMA_API_BASE", "http://localhost:11434")
    
    @staticmethod
    def setup_environment():
        """Setup Ollama environment variables"""
        host = os.getenv("OLLAMA_HOST", "localhost")
        port = os.getenv("OLLAMA_PORT", "11434")
        use_ssl = os.getenv("OLLAMA_USE_SSL", "false").lower() == "true"
        
        protocol = "https" if use_ssl else "http"
        base_url = f"{protocol}://{host}:{port}"
        
        os.environ["OLLAMA_API_BASE"] = base_url
        return base_url
    
    @staticmethod
    def is_available() -> bool:
        """Check if Ollama server is available"""
        try:
            response = requests.get(f"{OllamaConfig.get_base_url()}/api/version", timeout=5)
            return response.status_code == 200
        except:
            return False
    
    def test_connection(self) -> tuple[bool, str]:
        """Test connection to Ollama server, trying both HTTP and HTTPS"""
        endpoints = [
            "/api/version",
            "/api/tags",
            "/api/generate"
        ]
        
        # Try HTTP first
        for endpoint in endpoints:
            try:
                response = requests.get(f"http://{self.host}:{self.port}{endpoint}", timeout=5)
                if response.status_code == 200:
                    self.use_ssl = False
                    self.base_url = self._build_base_url()
                    return True, f"Connected via HTTP. Endpoint: {endpoint}. Version: {response.json().get('version', 'unknown')}"
            except requests.exceptions.SSLError:
                continue
            except Exception as e:
                continue

        # Try HTTPS if HTTP fails
        for endpoint in endpoints:
            try:
                response = requests.get(f"https://{self.host}:{self.port}{endpoint}", 
                                     timeout=5, 
                                     verify=False)  # verify=False for self-signed certs
                if response.status_code == 200:
                    self.use_ssl = True
                    self.base_url = self._build_base_url()
                    return True, f"Connected via HTTPS. Endpoint: {endpoint}. Version: {response.json().get('version', 'unknown')}"
            except Exception as e:
                continue

        return False, "No successful connection established"
