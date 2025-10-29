"""
Main entry point for the Clothing Reviews Analyzer.
Orchestrates the complete analysis pipeline.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from fashion_reviews_analyzer.config.settings import Config
from fashion_reviews_analyzer.data.loader import DataLoader
from fashion_reviews_analyzer.embeddings.generator import EmbeddingGenerator
from fashion_reviews_analyzer.database.chromadb_client import ChromaDBClient
from fashion_reviews_analyzer.visualization.plots import PlotGenerator

def main():
    """Main execution function."""
    try:
        # Initialize components
        print("🚀 Starting Clothing Reviews Analysis System")
        print("=" * 60)
        
        # Load and preprocess data
        data_loader = DataLoader()
        reviews_df = data_loader.load_reviews()
        review_texts = data_loader.preprocess_texts()
        
        # Generate embeddings
        embedding_generator = EmbeddingGenerator()
        embeddings = embedding_generator.generate_embeddings(review_texts)
        embeddings = embedding_generator.validate_embeddings(embeddings)
        embeddings_array = embedding_generator.embeddings_to_array(embeddings)
        
        # Create visualizations
        plot_generator = PlotGenerator()
        embeddings_2d = plot_generator.create_tsne_visualization(embeddings_array, reviews_df)
        
        # Setup ChromaDB
        db_client = ChromaDBClient()
        collection = db_client.setup_collection()
        
        # Get metadata and populate database
        metadata = data_loader.get_review_metadata(list(range(len(embeddings))))
        db_client.populate_collection(embeddings, review_texts, metadata)
        
        # Generate statistics
        stats = db_client.get_collection_stats()
        plot_generator.create_statistics_plot(stats)
        
        # Print summary
        print("\n" + "=" * 60)
        print("✅ Analysis Complete!")
        print(f"📊 Processed: {len(embeddings)} reviews")
        print(f"💾 Database: {stats.get('collection_name', 'N/A')}")
        print(f"📈 Average Rating: {stats.get('average_rating', 0):.2f}/5.0")
        print(f"🎯 Recommended: {stats.get('recommended_percentage', 0):.1f}%")
        print(f"📋 Plots Created: {len(plot_generator.get_created_plots())}")
        
        # Show created files
        print(f"\n📁 Generated Files:")
        for plot in plot_generator.get_created_plots():
            print(f"   • {plot}")
        
        print(f"\n🎉 System ready for recommendations and analysis!")
        
        return {
            'embeddings': embeddings,
            'embeddings_2d': embeddings_2d,
            'db_client': db_client,
            'data_loader': data_loader,
            'stats': stats
        }
        
    except Exception as e:
        print(f"❌ Error during execution: {e}")
        raise

if __name__ == "__main__":
    result = main()