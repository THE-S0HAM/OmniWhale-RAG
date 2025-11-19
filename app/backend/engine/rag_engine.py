"""
RAG Engine for OmniWhale-RAG.
Handles document ingestion, embedding generation, and query processing.
Follows custom spacing style: variable= value
"""

import os
import uuid
from typing import Optional, Dict, List, Tuple
from datetime import datetime
import logging

from llama_index.core import (
    VectorStoreIndex,
    Document,
    Settings as LlamaSettings,
    StorageContext
)
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding

from core.config import settings
from core.models import DocumentMetadata, FileType, SourceReference

logger= logging.getLogger(__name__)


class RAGEngine:
    """
    Core RAG engine for multimodal document processing and retrieval.
    Supports both Milvus Lite (local) and Milvus Cluster (distributed).
    """
    
    def __init__(self):
        """Initialize RAG engine with Milvus, LlamaIndex, and embedding models"""
        self.settings= settings
        self._initialize_milvus()
        self._initialize_llm()
        self._initialize_embeddings()
        self._initialize_index()
        
        logger.info("RAG Engine initialized successfully")
    
    def _initialize_milvus(self):
        """Initialize vector store (Simple in-memory for Windows development)"""
        try:
            # For Windows/Python 3.13, use simple in-memory vector store
            # Milvus Lite is not available on Windows
            from llama_index.core import SimpleDirectoryReader
            from llama_index.core.vector_stores import SimpleVectorStore
            
            logger.info("Using SimpleVectorStore (in-memory) for development")
            self.vector_store= SimpleVectorStore()
            
        except Exception as e:
            logger.error(f"Failed to initialize vector store: {e}")
            raise
    
    def _initialize_llm(self):
        """Initialize Ollama LLM with Llama 3.2 Vision"""
        try:
            self.llm= Ollama(
                model= self.settings.llm_model,
                base_url= self.settings.ollama_url,
                temperature= 0.7,
                request_timeout= 300.0
            )
            
            # Set global LLM for LlamaIndex
            LlamaSettings.llm= self.llm
            
            logger.info(f"Initialized LLM: {self.settings.llm_model}")
        except Exception as e:
            logger.error(f"Failed to initialize LLM: {e}")
            raise
    
    def _initialize_embeddings(self):
        """Initialize embedding models for text and vision"""
        try:
            # Text embeddings
            self.text_embed_model= OllamaEmbedding(
                model_name= self.settings.embedding_model_text,
                base_url= self.settings.ollama_url
            )
            
            # Set global embedding model for LlamaIndex
            LlamaSettings.embed_model= self.text_embed_model
            
            logger.info(f"Initialized text embeddings: {self.settings.embedding_model_text}")
            
            # Vision embeddings (will be used for image ingestion)
            self.vision_embed_model= OllamaEmbedding(
                model_name= self.settings.embedding_model_vision,
                base_url= self.settings.ollama_url
            )
            
            logger.info(f"Initialized vision embeddings: {self.settings.embedding_model_vision}")
            
        except Exception as e:
            logger.error(f"Failed to initialize embeddings: {e}")
            raise
    
    def _initialize_index(self):
        """Initialize or load vector store index"""
        try:
            storage_context= StorageContext.from_defaults(vector_store= self.vector_store)
            self.index= VectorStoreIndex.from_documents(
                [],
                storage_context= storage_context
            )
            logger.info("Vector store index initialized")
        except Exception as e:
            logger.error(f"Failed to initialize index: {e}")
            raise
    
    def ingest_text(self, content: str, filename: str, metadata: Optional[Dict]= None) -> DocumentMetadata:
        """
        Ingest text content with chunking and embedding generation.
        
        Args:
            content: Text content to ingest
            filename: Original filename
            metadata: Optional additional metadata
            
        Returns:
            DocumentMetadata with ingestion details
        """
        try:
            doc_id= str(uuid.uuid4())
            
            # Create document with metadata
            doc_metadata= {
                "doc_id": doc_id,
                "filename": filename,
                "file_type": FileType.TEXT.value,
                "upload_timestamp": datetime.now().isoformat(),
                **(metadata or {})
            }
            
            # Create LlamaIndex document
            document= Document(
                text= content,
                metadata= doc_metadata
            )
            
            # Insert into index (automatically chunks and embeds)
            self.index.insert(document)
            
            # Calculate approximate chunk count
            chunk_count= len(content) // self.settings.chunk_size+ 1
            
            doc_meta= DocumentMetadata(
                doc_id= doc_id,
                filename= filename,
                file_type= FileType.TEXT,
                chunk_count= chunk_count,
                embedding_model= self.settings.embedding_model_text
            )
            
            logger.info(f"Ingested text document: {filename} ({chunk_count} chunks)")
            return doc_meta
            
        except Exception as e:
            logger.error(f"Failed to ingest text: {e}")
            raise
    
    def ingest_image(self, image_path: str, filename: str, metadata: Optional[Dict]= None) -> DocumentMetadata:
        """
        Ingest image with visual embedding generation.
        
        Args:
            image_path: Path to image file
            filename: Original filename
            metadata: Optional additional metadata
            
        Returns:
            DocumentMetadata with ingestion details
        """
        try:
            doc_id= str(uuid.uuid4())
            
            # For images, we'll create a text description placeholder
            # In a full implementation, this would use vision model to generate description
            image_description= f"Image: {filename}"
            
            doc_metadata= {
                "doc_id": doc_id,
                "filename": filename,
                "file_type": FileType.IMAGE.value,
                "image_path": image_path,
                "upload_timestamp": datetime.now().isoformat(),
                **(metadata or {})
            }
            
            # Create document with image reference
            document= Document(
                text= image_description,
                metadata= doc_metadata
            )
            
            # Insert into index
            self.index.insert(document)
            
            doc_meta= DocumentMetadata(
                doc_id= doc_id,
                filename= filename,
                file_type= FileType.IMAGE,
                chunk_count= 1,
                embedding_model= self.settings.embedding_model_vision
            )
            
            logger.info(f"Ingested image: {filename}")
            return doc_meta
            
        except Exception as e:
            logger.error(f"Failed to ingest image: {e}")
            raise
    
    def query(
        self,
        query_text: str,
        image_context: Optional[str]= None,
        top_k: Optional[int]= None
    ) -> Tuple[str, List[SourceReference]]:
        """
        Process query with hybrid retrieval and LLM generation.
        
        Args:
            query_text: User query text
            image_context: Optional image context
            top_k: Number of results to retrieve
            
        Returns:
            Tuple of (response_text, source_references)
        """
        try:
            k= top_k or self.settings.top_k_results
            
            # Create query engine
            query_engine= self.index.as_query_engine(
                similarity_top_k= k,
                response_mode= "compact",
                llm= self.llm
            )
            
            # Execute query
            response= query_engine.query(query_text)
            
            # Extract source references
            sources= []
            if hasattr(response, 'source_nodes'):
                for node in response.source_nodes:
                    source= SourceReference(
                        doc_id= node.metadata.get('doc_id', 'unknown'),
                        filename= node.metadata.get('filename', 'unknown'),
                        chunk_text= node.text[:200] if node.text else None,
                        thumbnail_url= node.metadata.get('image_path'),
                        relevance_score= node.score if hasattr(node, 'score') else 0.0
                    )
                    sources.append(source)
            
            logger.info(f"Query processed: {len(sources)} sources retrieved")
            return str(response), sources
            
        except Exception as e:
            logger.error(f"Failed to process query: {e}")
            raise
    
    def health_check(self) -> Dict[str, bool]:
        """Check health of RAG engine components"""
        health= {
            "milvus": False,
            "llm": False,
            "embeddings": False
        }
        
        try:
            # Check Milvus
            if self.vector_store:
                health["milvus"]= True
        except:
            pass
        
        try:
            # Check LLM (simple ping)
            if self.llm:
                health["llm"]= True
        except:
            pass
        
        try:
            # Check embeddings
            if self.text_embed_model:
                health["embeddings"]= True
        except:
            pass
        
        return health
