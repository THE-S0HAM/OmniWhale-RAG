"""
Configuration module for OmniWhale-RAG backend.
Uses pydantic-settings for type-safe environment variable management.
"""

from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables.
    Follows custom spacing style: variable= value
    """
    
    # Ollama configuration
    ollama_url: str= "http://localhost:11434"
    llm_model: str= "llama3.2-vision"
    
    # Milvus configuration
    milvus_path: str= "./milvus_data/omniwhale.db"
    milvus_host: Optional[str]= None
    milvus_port: Optional[int]= None
    use_milvus_cluster: bool= False
    
    # Embedding models
    embedding_model_text: str= "nomic-embed-text"
    embedding_model_vision: str= "nomic-embed-vision"
    
    # RAG parameters
    top_k_results: int= 5
    chunk_size: int= 512
    chunk_overlap: int= 50
    
    # File upload limits
    max_file_size_mb: int= 50
    
    # Hardware optimization
    use_gpu: bool= True
    use_npu: bool= False
    quantization_bits: int= 4
    
    class Config:
        env_file= ".env"
        env_file_encoding= "utf-8"


# Singleton settings instance
settings= Settings()
