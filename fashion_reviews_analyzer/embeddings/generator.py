"""
Embeddings generation module.
Handles OpenAI API interactions for text embeddings.
"""

from openai import OpenAI
from typing import List
import numpy as np
from ..config.settings import Config

class EmbeddingGenerator:
    """Handles generation of text embeddings using OpenAI API."""
    
    def __init__(self):
        self.client = OpenAI(api_key=Config.OPENAI_API_TOKEN)
        self.embeddings_cache = {}
    
    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a list of texts using OpenAI API.
        
        Args:
            texts: List of text strings to embed
        
        Returns:
            List of embedding vectors
        """
        print("Creating embeddings...")
        
        # Process in smaller batches to avoid API limits
        batch_size = Config.BATCH_SIZE
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            batch_num = i//batch_size + 1
            total_batches = (len(texts)-1)//batch_size + 1
            
            print(f"Processing batch {batch_num}/{total_batches}...")
            
            try:
                response = self.client.embeddings.create(
                    model=Config.OPENAI_MODEL, 
                    input=batch
                )
                response_dict = dict(response.model_dump())
                
                batch_embeddings = [data['embedding'] for data in response_dict['data']]
                all_embeddings.extend(batch_embeddings)
                
            except Exception as e:
                print(f"Error processing batch {batch_num}: {e}")
                raise
        
        print(f"Successfully created {len(all_embeddings)} embeddings")
        print(f"Embedding dimension: {len(all_embeddings[0]) if all_embeddings else 0}")
        
        return all_embeddings
    
    def generate_single_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for a single text.
        
        Args:
            text: Text string to embed
        
        Returns:
            Embedding vector
        """
        # Check cache first
        if text in self.embeddings_cache:
            return self.embeddings_cache[text]
        
        try:
            response = self.client.embeddings.create(
                model=Config.OPENAI_MODEL, 
                input=[text]
            )
            response_dict = dict(response.model_dump())
            embedding = response_dict['data'][0]['embedding']
            
            # Cache the result
            self.embeddings_cache[text] = embedding
            return embedding
            
        except Exception as e:
            print(f"Error generating embedding for text: {e}")
            raise
    
    def validate_embeddings(self, embeddings: List[List[float]]) -> List[List[float]]:
        """
        Validate embeddings have correct dimensions.
        
        Args:
            embeddings: List of embedding vectors
        
        Returns:
            Filtered list of valid embeddings
        """
        expected_dim = Config.EMBEDDING_DIMENSION
        
        # Validate all embeddings have correct dimensions
        valid_embeddings = [
            emb for emb in embeddings 
            if len(emb) == expected_dim
        ]
        
        if len(valid_embeddings) == len(embeddings):
            print("All embeddings have correct dimensions")
        else:
            print(f"Warning: {len(embeddings) - len(valid_embeddings)} embeddings filtered out due to incorrect dimensions")
        
        return valid_embeddings
    
    def embeddings_to_array(self, embeddings: List[List[float]]) -> np.ndarray:
        """
        Convert embeddings list to numpy array.
        
        Args:
            embeddings: List of embedding vectors
        
        Returns:
            NumPy array of embeddings
        """
        return np.array(embeddings)