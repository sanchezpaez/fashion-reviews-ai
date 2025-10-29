"""
ChromaDB client module.
Handles vector database operations for persistent storage and retrieval.
"""

import chromadb
from typing import List, Dict, Any, Optional
from datetime import datetime
from ..config.settings import Config

class ChromaDBClient:
    """Handles ChromaDB operations for storing and querying embeddings."""
    
    def __init__(self):
        self.client = chromadb.PersistentClient(path=Config.CHROMADB_PATH)
        self.collection = None
        self.collection_name = None
    
    def setup_collection(self, date_suffix: bool = True) -> chromadb.Collection:
        """
        Initialize ChromaDB collection.
        
        Args:
            date_suffix: Whether to add date suffix to collection name
        
        Returns:
            ChromaDB collection object
        """
        # Generate collection name
        if date_suffix:
            date_str = datetime.now().strftime('%Y%m%d')
            self.collection_name = f"{Config.COLLECTION_PREFIX}_{date_str}"
        else:
            self.collection_name = Config.COLLECTION_PREFIX
        
        try:
            # Try to get existing collection
            self.collection = self.client.get_collection(name=self.collection_name)
            print(f"📚 Using existing collection: {self.collection_name}")
        except:
            # Create new collection if it doesn't exist
            self.collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"description": "Clothing reviews embeddings for recommendations"}
            )
            print(f"📚 Created new collection: {self.collection_name}")
        
        return self.collection
    
    def populate_collection(self, 
                           embeddings: List[List[float]], 
                           documents: List[str], 
                           metadatas: List[Dict[str, Any]]) -> bool:
        """
        Populate ChromaDB collection with embeddings and metadata.
        
        Args:
            embeddings: List of embedding vectors
            documents: List of review texts
            metadatas: List of metadata dictionaries
        
        Returns:
            True if successful
        """
        if self.collection is None:
            raise ValueError("Collection not initialized. Call setup_collection() first.")
        
        # Generate IDs
        ids = [f"review_{i}" for i in range(len(embeddings))]
        
        try:
            self.collection.add(
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
                ids=ids
            )
            print(f"✅ Added {len(embeddings)} reviews to ChromaDB")
            return True
        except Exception as e:
            print(f"ℹ️  Collection already populated or error: {e}")
            return False
    
    def query_similar(self, 
                     query_embedding: List[float], 
                     n_results: int = 5, 
                     filters: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Query collection for similar embeddings.
        
        Args:
            query_embedding: Query embedding vector
            n_results: Number of results to return
            filters: Optional metadata filters
        
        Returns:
            Query results dictionary
        """
        if self.collection is None:
            raise ValueError("Collection not initialized. Call setup_collection() first.")
        
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where=filters
            )
            return results
        except Exception as e:
            print(f"Error querying collection: {e}")
            raise
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the collection.
        
        Returns:
            Dictionary with collection statistics
        """
        if self.collection is None:
            raise ValueError("Collection not initialized. Call setup_collection() first.")
        
        try:
            collection_data = self.collection.get()
            total_items = len(collection_data['documents'])
            
            # Calculate metadata statistics
            metadatas = collection_data['metadatas']
            ratings = [meta['rating'] for meta in metadatas]
            departments = [meta['department'] for meta in metadatas]
            ages = [meta['age'] for meta in metadatas if meta['age'] > 0]
            recommended_count = sum(1 for meta in metadatas if meta['recommended'])
            
            # Department distribution
            dept_counts = {}
            for dept in departments:
                dept_counts[dept] = dept_counts.get(dept, 0) + 1
            
            return {
                'total_items': total_items,
                'average_rating': sum(ratings) / len(ratings) if ratings else 0,
                'recommended_percentage': (recommended_count / total_items * 100) if total_items > 0 else 0,
                'average_age': sum(ages) / len(ages) if ages else 0,
                'department_distribution': dept_counts,
                'collection_name': self.collection_name
            }
        except Exception as e:
            print(f"Error getting collection stats: {e}")
            return {}
    
    def delete_collection(self) -> bool:
        """
        Delete the current collection.
        
        Returns:
            True if successful
        """
        if self.collection_name is None:
            return False
        
        try:
            self.client.delete_collection(name=self.collection_name)
            print(f"🗑️ Deleted collection: {self.collection_name}")
            self.collection = None
            self.collection_name = None
            return True
        except Exception as e:
            print(f"Error deleting collection: {e}")
            return False