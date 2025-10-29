"""
Visualization module.
Handles creation of plots and charts for data analysis.
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE
from typing import List, Optional
import pandas as pd
from ..config.settings import Config

class PlotGenerator:
    """Handles generation of various plots and visualizations."""
    
    def __init__(self):
        self.plots_created = []
    
    def create_tsne_visualization(self, 
                                 embeddings_array: np.ndarray,
                                 reviews_df: pd.DataFrame,
                                 save_plots: bool = True) -> np.ndarray:
        """
        Create t-SNE visualization of embeddings.
        
        Args:
            embeddings_array: NumPy array of embeddings
            reviews_df: DataFrame with review metadata
            save_plots: Whether to save plots to files
        
        Returns:
            2D t-SNE coordinates
        """
        print("Applying dimensionality reduction...")
        
        # Check if we have enough data for t-SNE
        if embeddings_array.shape[1] < 2:
            raise ValueError(
                f"Cannot run t-SNE with n_components=2 on data with only {embeddings_array.shape[1]} feature(s). "
                "Please provide embeddings with at least 2 features (columns)."
            )
        
        # Apply t-SNE for dimensionality reduction to 2D
        perplexity = min(Config.TSNE_PERPLEXITY, len(embeddings_array) - 1)
        
        try:
            tsne = TSNE(
                n_components=Config.TSNE_COMPONENTS, 
                perplexity=perplexity, 
                random_state=Config.TSNE_RANDOM_STATE,
                n_jobs=1  # Force single thread to avoid threadpoolctl issues
            )
            embeddings_2d = tsne.fit_transform(embeddings_array)
        except Exception as e:
            print(f"⚠️ t-SNE failed with error: {e}")
            print("Using PCA as fallback for dimensionality reduction...")
            from sklearn.decomposition import PCA
            pca = PCA(n_components=2, random_state=Config.TSNE_RANDOM_STATE)
            embeddings_2d = pca.fit_transform(embeddings_array)
        
        print(f"Reduced embeddings to 2D: {embeddings_2d.shape}")
        
        if save_plots:
            self._create_detailed_plot(embeddings_2d, reviews_df)
            self._create_clean_plot(embeddings_2d, reviews_df)
        
        return embeddings_2d
    
    def _create_detailed_plot(self, embeddings_2d: np.ndarray, reviews_df: pd.DataFrame):
        """Create detailed plot with annotations."""
        plt.figure(figsize=(14, 10))
        
        # Create colors and sizes based on ratings
        colors = []
        sizes = []
        for i in range(len(embeddings_2d)):
            if i < len(reviews_df):
                rating = reviews_df.iloc[i]['Rating']
                colors.append(rating)
                sizes.append(30 + rating * 10)  # Size based on rating
            else:
                colors.append(3)  # Default rating
                sizes.append(50)
        
        scatter = plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], 
                             c=colors, s=sizes, alpha=0.6, cmap='viridis')
        
        # Add colorbar
        plt.colorbar(scatter, label='Rating (1-5)')
        
        # Add annotations with review titles - proportional sampling by rating
        titles = reviews_df['Title'].fillna('').tolist()
        max_annotations = 15
        
        # Ensure we only work with data that matches embeddings
        actual_data_size = min(len(embeddings_2d), len(reviews_df))
        working_df = reviews_df.iloc[:actual_data_size].copy()
        working_df.reset_index(drop=True, inplace=True)
        
        # Get proportional sample by rating
        selected_indices = self._get_proportional_sample_by_rating(working_df, max_annotations)
        
        # Debug info about selected samples
        print(f"📊 Selected {len(selected_indices)} annotations proportionally by rating:")
        rating_distribution = working_df.iloc[selected_indices]['Rating'].value_counts().sort_index()
        for rating, count in rating_distribution.items():
            print(f"   Rating {rating}: {count} samples")
        
        for i in selected_indices:
            if i < len(titles) and i < len(embeddings_2d) and titles[i]:  # Safety checks
                plt.annotate(titles[i][:25], (embeddings_2d[i, 0], embeddings_2d[i, 1]), 
                            fontsize=7, alpha=0.8, 
                            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7))
        
        plt.title("2D Visualization of Clothing Reviews Embeddings\n(Color = Rating, Size = Rating-based)", 
                  fontsize=14, fontweight='bold')
        plt.xlabel("t-SNE Component 1", fontsize=12)
        plt.ylabel("t-SNE Component 2", fontsize=12)
        plt.grid(True, alpha=0.3)
        
        # Save the plot
        filename = Config.VISUALIZATION_FILE
        plt.savefig(filename, dpi=Config.PLOT_DPI, bbox_inches='tight')
        print(f"📊 Plot saved as: {filename}")
        self.plots_created.append(filename)
        
        plt.close()
    
    def _create_clean_plot(self, embeddings_2d: np.ndarray, reviews_df: pd.DataFrame):
        """Create clean plot without annotations."""
        plt.figure(figsize=(12, 8))
        
        # Create colors based on ratings
        colors = []
        for i in range(len(embeddings_2d)):
            if i < len(reviews_df):
                rating = reviews_df.iloc[i]['Rating']
                colors.append(rating)
            else:
                colors.append(3)  # Default rating
        
        scatter = plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], 
                              c=colors, s=60, alpha=0.7, cmap='plasma')
        plt.colorbar(scatter, label='Rating (1-5)')
        plt.title("Clothing Reviews Embeddings - Clean View", fontsize=14, fontweight='bold')
        plt.xlabel("t-SNE Component 1", fontsize=12)
        plt.ylabel("t-SNE Component 2", fontsize=12)
        plt.grid(True, alpha=0.3)
        
        # Save the plot
        filename = Config.CLEAN_VISUALIZATION_FILE
        plt.savefig(filename, dpi=Config.PLOT_DPI, bbox_inches='tight')
        print(f"📊 Clean plot saved as: {filename}")
        self.plots_created.append(filename)
        
        plt.close()
    
    def create_statistics_plot(self, stats: dict):
        """
        Create a statistics visualization.
        
        Args:
            stats: Statistics dictionary from ChromaDB
        """
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # Department distribution pie chart
        if 'department_distribution' in stats:
            dept_data = stats['department_distribution']
            # Filter out empty departments and get top 5
            dept_data = {k: v for k, v in dept_data.items() if k}
            top_depts = dict(sorted(dept_data.items(), key=lambda x: x[1], reverse=True)[:5])
            
            ax1.pie(top_depts.values(), labels=top_depts.keys(), autopct='%1.1f%%')
            ax1.set_title('Department Distribution')
        
        # Rating distribution histogram
        ax2.bar(['Total Items', 'Recommended'], 
                [stats.get('total_items', 0), 
                 stats.get('total_items', 0) * stats.get('recommended_percentage', 0) / 100])
        ax2.set_title('Items vs Recommended')
        ax2.set_ylabel('Count')
        
        # Summary statistics
        ax3.text(0.1, 0.8, f"Average Rating: {stats.get('average_rating', 0):.2f}/5.0", fontsize=12)
        ax3.text(0.1, 0.6, f"Average Age: {stats.get('average_age', 0):.1f} years", fontsize=12)
        ax3.text(0.1, 0.4, f"Recommended: {stats.get('recommended_percentage', 0):.1f}%", fontsize=12)
        ax3.text(0.1, 0.2, f"Total Reviews: {stats.get('total_items', 0)}", fontsize=12)
        ax3.set_title('Summary Statistics')
        ax3.axis('off')
        
        # Collection info
        ax4.text(0.1, 0.5, f"Collection: {stats.get('collection_name', 'N/A')}", fontsize=10)
        ax4.text(0.1, 0.3, f"Database: ChromaDB", fontsize=10)
        ax4.set_title('Database Info')
        ax4.axis('off')
        
        plt.tight_layout()
        
        # Save statistics plot
        filename = "system_statistics.png"
        plt.savefig(filename, dpi=Config.PLOT_DPI, bbox_inches='tight')
        print(f"📊 Statistics plot saved as: {filename}")
        self.plots_created.append(filename)
        
        plt.close()
    
    def get_created_plots(self) -> List[str]:
        """Return list of created plot filenames."""
        return self.plots_created.copy()
    
    def _get_proportional_sample_by_rating(self, reviews_df: pd.DataFrame, max_samples: int) -> List[int]:
        """
        Get a proportional sample of indices based on rating distribution.
        
        Args:
            reviews_df: DataFrame with review data
            max_samples: Maximum number of samples to return
            
        Returns:
            List of indices representing proportional sample
        """
        if len(reviews_df) <= max_samples:
            return list(range(len(reviews_df)))
        
        # Count ratings distribution
        rating_counts = reviews_df['Rating'].value_counts().sort_index()
        total_reviews = len(reviews_df)
        
        selected_indices = []
        
        # Calculate proportional samples for each rating
        for rating in sorted(rating_counts.index):
            rating_mask = reviews_df['Rating'] == rating
            rating_indices = reviews_df[rating_mask].index.tolist()
            
            # Calculate how many samples this rating should get
            proportion = rating_counts[rating] / total_reviews
            samples_for_rating = max(1, int(proportion * max_samples))
            
            # Limit to available indices and max samples remaining
            available_samples = max_samples - len(selected_indices)
            samples_to_take = min(samples_for_rating, len(rating_indices), available_samples)
            
            if samples_to_take > 0:
                # Select evenly distributed samples from this rating group
                if len(rating_indices) <= samples_to_take:
                    selected_indices.extend(rating_indices)
                else:
                    # Use numpy to get evenly spaced indices
                    step = len(rating_indices) / samples_to_take
                    sample_indices = [rating_indices[int(i * step)] for i in range(samples_to_take)]
                    selected_indices.extend(sample_indices)
            
            # Stop if we've reached max samples
            if len(selected_indices) >= max_samples:
                break
        
        return selected_indices[:max_samples]