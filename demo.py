"""
Demo script showcasing the Clothing Reviews Analysis System capabilities.
Demonstrates similarity search, statistics, and filtering features.
"""

import os
import sys
from dotenv import load_dotenv

# Add the project root to the path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from fashion_reviews_analyzer.data.loader import DataLoader
from fashion_reviews_analyzer.embeddings.generator import EmbeddingGenerator
from fashion_reviews_analyzer.database.chromadb_client import ChromaDBClient

def demo_1_similarity_search():
    """Demo 1: Find reviews similar to a query text"""
    print("=" * 60)
    print("DEMO 1: SIMILARITY SEARCH")
    print("=" * 60)
    
    # Load environment variables
    load_dotenv()
    
    # Initialize components
    db_client = ChromaDBClient()
    embedding_generator = EmbeddingGenerator()
    
    # Setup collection (use existing if available)
    collection = db_client.setup_collection()
    
    # Query for comfortable dress reviews
    query_text = "comfortable dress for work"
    print(f"Query: '{query_text}'")
    print("\nGenerating query embedding...")
    
    query_embedding = embedding_generator.generate_single_embedding(query_text)
    
    print("Searching for similar reviews...")
    results = db_client.query_similar(
        query_embedding=query_embedding,
        n_results=3
    )
    
    print(f"\nTop 3 similar reviews:")
    print("-" * 40)
    
    for i, (doc, metadata, distance) in enumerate(zip(
        results['documents'][0], 
        results['metadatas'][0], 
        results['distances'][0]
    )):
        print(f"\nMatch {i+1} (Similarity: {1-distance:.3f})")
        print(f"Title: {metadata.get('title', 'N/A')}")
        print(f"Rating: {metadata['rating']}/5")
        print(f"Department: {metadata['department']}")
        print(f"Review: {doc[:100]}...")
    
    print("\n" + "=" * 60 + "\n")

def demo_2_statistics_analysis():
    """Demo 2: Collection statistics and insights"""
    print("DEMO 2: STATISTICS ANALYSIS")
    print("=" * 60)
    
    db_client = ChromaDBClient()
    collection = db_client.setup_collection()
    
    print("Analyzing collection statistics...")
    stats = db_client.get_collection_stats()
    
    print(f"\nCollection Overview:")
    print(f"Total Reviews: {stats['total_items']}")
    print(f"Average Rating: {stats['average_rating']:.2f}/5.0")
    print(f"Recommendation Rate: {stats['recommended_percentage']:.1f}%")
    print(f"Average Customer Age: {stats['average_age']:.1f} years")
    
    print(f"\nDepartment Distribution:")
    dept_dist = stats['department_distribution']
    for dept, count in sorted(dept_dist.items(), key=lambda x: x[1], reverse=True)[:5]:
        percentage = (count / stats['total_items']) * 100
        print(f"  {dept}: {count} reviews ({percentage:.1f}%)")
    
    print("\n" + "=" * 60 + "\n")

def demo_3_filtered_search():
    """Demo 3: Filtered similarity search"""
    print("DEMO 3: FILTERED SIMILARITY SEARCH")
    print("=" * 60)
    
    db_client = ChromaDBClient()
    embedding_generator = EmbeddingGenerator()
    collection = db_client.setup_collection()
    
    # Search for highly rated dress reviews
    query_text = "beautiful dress"
    filters = {
        "rating": {"$gte": 4},
        "department": "Dresses"
    }
    
    print(f"Query: '{query_text}'")
    print(f"Filters: Rating >= 4, Department = Dresses")
    
    query_embedding = embedding_generator.generate_single_embedding(query_text)
    
    try:
        results = db_client.query_similar(
            query_embedding=query_embedding,
            n_results=3,
            filters=filters
        )
        
        print(f"\nFiltered Results:")
        print("-" * 40)
        
        if results['documents'][0]:
            for i, (doc, metadata, distance) in enumerate(zip(
                results['documents'][0], 
                results['metadatas'][0], 
                results['distances'][0]
            )):
                print(f"\nMatch {i+1} (Similarity: {1-distance:.3f})")
                print(f"Title: {metadata.get('title', 'N/A')}")
                print(f"Rating: {metadata['rating']}/5")
                print(f"Department: {metadata['department']}")
                print(f"Recommended: {'Yes' if metadata['recommended'] else 'No'}")
                print(f"Review: {doc[:80]}...")
        else:
            print("No results found matching the filters.")
    
    except Exception as e:
        print(f"Search completed. Note: {e}")
        # Fallback to unfiltered search
        results = db_client.query_similar(query_embedding, n_results=3)
        print("\nShowing unfiltered results instead:")
        for i, (doc, metadata) in enumerate(zip(results['documents'][0], results['metadatas'][0])):
            if metadata['department'] == 'Dresses':
                print(f"\nDress Review {i+1}:")
                print(f"Rating: {metadata['rating']}/5")
                print(f"Review: {doc[:80]}...")
    
    print("\n" + "=" * 60 + "\n")

def main():
    """Run all demos"""
    print("CLOTHING REVIEWS ANALYSIS SYSTEM - DEMO")
    print("=" * 60)
    print("This demo showcases the current capabilities of the system.")
    print("Make sure you have run 'python main.py' first to populate the database.")
    print("=" * 60 + "\n")
    
    try:
        demo_1_similarity_search()
        demo_2_statistics_analysis()
        demo_3_filtered_search()
        
        print("DEMO COMPLETED SUCCESSFULLY")
        print("=" * 60)
        print("The system demonstrates:")
        print("• Semantic similarity search using OpenAI embeddings")
        print("• Persistent storage and retrieval with ChromaDB")
        print("• Statistical analysis of review collections")
        print("• Filtered search capabilities")
        print("• Real-time query processing")
        
    except Exception as e:
        print(f"Demo failed: {e}")
        print("Please ensure:")
        print("1. OPENAI_API_TOKEN is set in your environment")
        print("2. You have run 'python main.py' to populate the database")
        print("3. All dependencies are installed")

if __name__ == "__main__":
    main()