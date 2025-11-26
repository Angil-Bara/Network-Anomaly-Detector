"""
 plots for research reports and presentations
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (confusion_matrix, roc_curve, auc, 
                             precision_recall_curve, average_precision_score)
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

# Set professional style
sns.set_style('whitegrid')
plt.rcParams['figure.dpi'] = 100
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 13
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 9

class VisualizationSuite:
    """
    Visualization tools for anomaly detection analysis
    """
    
    def __init__(self, figsize=(12, 6), save_dir='./figures'):
        """
        Args:
            figsize: Default figure size
            save_dir: Directory to save figures
        """
        self.figsize = figsize
        self.save_dir = save_dir
        
        import os
        os.makedirs(save_dir, exist_ok=True)
    
    def plot_dataset_overview(self, df, label_col='Label', save_name=None):
        """
        Create comprehensive dataset overview
        """
        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # 1. Label distribution
        ax1 = fig.add_subplot(gs[0, :2])
        label_counts = df[label_col].value_counts()
        colors = sns.color_palette('husl', len(label_counts))
        bars = ax1.bar(range(len(label_counts)), label_counts.values, color=colors)
        ax1.set_xticks(range(len(label_counts)))
        ax1.set_xticklabels(label_counts.index, rotation=45, ha='right')
        ax1.set_ylabel('Count')
        ax1.set_title('Attack Type Distribution', fontweight='bold')
        ax1.grid(axis='y', alpha=0.3)
        
        # Add count labels on bars
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height):,}', ha='center', va='bottom', fontsize=8)
        
        # 2. Binary distribution pie chart
        ax2 = fig.add_subplot(gs[0, 2])
        is_benign = df[label_col].isin(['BENIGN', 'normal'])
        binary_counts = pd.Series({
            'Normal': is_benign.sum(),
            'Attack': (~is_benign).sum()
        })
        colors_binary = ['#4CAF50', '#F44336']
        wedges, texts, autotexts = ax2.pie(binary_counts.values, 
                                            labels=binary_counts.index,
                                            autopct='%1.1f%%',
                                            colors=colors_binary,
                                            startangle=90)
        ax2.set_title('Binary Classification', fontweight='bold')
        
        # 3. Feature statistics (top features by variance)
        ax3 = fig.add_subplot(gs[1, :])
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            # Calculate variance
            variances = df[numeric_cols].var().sort_values(ascending=False).head(15)
            ax3.barh(range(len(variances)), variances.values, color='steelblue')
            ax3.set_yticks(range(len(variances)))
            ax3.set_yticklabels(variances.index, fontsize=8)
            ax3.set_xlabel('Variance')
            ax3.set_title('Top 15 Features by Variance', fontweight='bold')
            ax3.grid(axis='x', alpha=0.3)
        
        # 4. Dataset statistics table
        ax4 = fig.add_subplot(gs[2, :])
        ax4.axis('off')
        
        stats_data = [
            ['Total Records', f'{len(df):,}'],
            ['Total Features', len(df.columns)],
            ['Attack Types', label_counts.nunique()],
            ['Normal Traffic', f'{is_benign.sum():,} ({is_benign.sum()/len(df)*100:.1f}%)'],
            ['Attack Traffic', f'{(~is_benign).sum():,} ({(~is_benign).sum()/len(df)*100:.1f}%)'],
            ['Memory Usage', f'{df.memory_usage(deep=True).sum() / 1024**2:.1f} MB'],
        ]
        
        table = ax4.table(cellText=stats_data, 
                         colLabels=['Metric', 'Value'],
                         cellLoc='left',
                         loc='center',
                         bbox=[0.2, 0.2, 0.6, 0.6])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        
        # Style header
        for i in range(2):
            table[(0, i)].set_facecolor('#4CAF50')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        plt.suptitle('Dataset Overview', fontsize=16, fontweight='bold', y=0.98)
        
        if save_name:
            plt.savefig(f'{self.save_dir}/{save_name}', bbox_inches='tight', dpi=300)
        
        plt.show()
    
    def plot_model_comparison(self, results_dict, save_name=None):
        """
        Compare multiple models side-by-side
        
        Args:
            results_dict: Dict of {model_name: {metrics}} where metrics includes
                         precision, recall, f1_score, fpr, etc.
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        models = list(results_dict.keys())
        colors = sns.color_palette('Set2', len(models))
        
        # Extract metrics
        metrics_data = {
            'Precision': [results_dict[m]['precision'] for m in models],
            'Recall': [results_dict[m]['recall'] for m in models],
            'F1-Score': [results_dict[m]['f1_score'] for m in models],
            'FPR': [results_dict[m]['fpr'] for m in models]
        }
        
        # 1. Performance metrics comparison
        ax1 = axes[0, 0]
        x = np.arange(len(models))
        width = 0.25
        
        for i, (metric, values) in enumerate(list(metrics_data.items())[:3]):
            ax1.bar(x + i*width, values, width, label=metric, alpha=0.8)
        
        ax1.set_ylabel('Score')
        ax1.set_title('Performance Metrics Comparison', fontweight='bold')
        ax1.set_xticks(x + width)
        ax1.set_xticklabels(models, rotation=45, ha='right')
        ax1.legend()
        ax1.set_ylim([0, 1])
        ax1.grid(axis='y', alpha=0.3)
        
        # 2. False Positive Rate
        ax2 = axes[0, 1]
        ax2.bar(models, metrics_data['FPR'], color=colors, alpha=0.7)
        ax2.set_ylabel('False Positive Rate')
        ax2.set_title('False Positive Rate Comparison', fontweight='bold')
        ax2.set_xticklabels(models, rotation=45, ha='right')
        ax2.set_ylim([0, max(metrics_data['FPR']) * 1.2])
        ax2.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for i, v in enumerate(metrics_data['FPR']):
            ax2.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
        
        # 3. Radar chart for overall comparison
        ax3 = axes[1, 0]
        ax3 = plt.subplot(2, 2, 3, projection='polar')
        
        categories = ['Precision', 'Recall', 'F1-Score', '1-FPR']
        num_vars = len(categories)
        angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
        angles += angles[:1]
        
        for i, model in enumerate(models):
            values = [
                results_dict[model]['precision'],
                results_dict[model]['recall'],
                results_dict[model]['f1_score'],
                1 - results_dict[model]['fpr']
            ]
            values += values[:1]
            
            ax3.plot(angles, values, 'o-', linewidth=2, label=model, color=colors[i])
            ax3.fill(angles, values, alpha=0.15, color=colors[i])
        
        ax3.set_xticks(angles[:-1])
        ax3.set_xticklabels(categories, size=9)
        ax3.set_ylim(0, 1)
        ax3.set_title('Overall Performance Radar', fontweight='bold', pad=20)
        ax3.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
        ax3.grid(True)
        
        # 4. Confusion matrix for best model
        ax4 = axes[1, 1]
        best_model = max(models, key=lambda m: results_dict[m]['f1_score'])
        
        # Create sample confusion matrix (you'd pass actual TP, FP, TN, FN)
        if 'tp' in results_dict[best_model]:
            cm = np.array([
                [results_dict[best_model]['tn'], results_dict[best_model]['fp']],
                [results_dict[best_model]['fn'], results_dict[best_model]['tp']]
            ])
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax4,
                       xticklabels=['Normal', 'Attack'],
                       yticklabels=['Normal', 'Attack'],
                       cbar_kws={'label': 'Count'})
            ax4.set_ylabel('True Label')
            ax4.set_xlabel('Predicted Label')
            ax4.set_title(f'Confusion Matrix - {best_model} (Best)', fontweight='bold')
        else:
            ax4.text(0.5, 0.5, 'Confusion Matrix\nData Not Available', 
                    ha='center', va='center', fontsize=12)
            ax4.axis('off')
        
        plt.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_name:
            plt.savefig(f'{self.save_dir}/{save_name}', bbox_inches='tight', dpi=300)
        
        plt.show()
    
    def plot_roc_curves_multi(self, models_data, save_name=None):
        """
        Plot ROC curves for multiple models
        
        Args:
            models_data: Dict of {model_name: {'y_true': [...], 'y_scores': [...]}}
        """
        fig, ax = plt.subplots(figsize=(10, 8))
        
        colors = sns.color_palette('tab10', len(models_data))
        
        for i, (model_name, data) in enumerate(models_data.items()):
            y_true = data['y_true']
            y_scores = data['y_scores']
            
            fpr, tpr, _ = roc_curve(y_true, y_scores)
            roc_auc = auc(fpr, tpr)
            
            ax.plot(fpr, tpr, linewidth=2.5, 
                   label=f'{model_name} (AUC = {roc_auc:.3f})',
                   color=colors[i])
        
        # Plot random classifier
        ax.plot([0, 1], [0, 1], 'k--', linewidth=1.5, label='Random Classifier', alpha=0.5)
        
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title('ROC Curves - Model Comparison', fontsize=14, fontweight='bold')
        ax.legend(loc='lower right', fontsize=10)
        ax.grid(alpha=0.3)
        ax.set_xlim([-0.02, 1.02])
        ax.set_ylim([-0.02, 1.02])
        
        plt.tight_layout()
        
        if save_name:
            plt.savefig(f'{self.save_dir}/{save_name}', bbox_inches='tight', dpi=300)
        
        plt.show()
    
    def plot_precision_recall_curves(self, models_data, save_name=None):
        """
        Plot Precision-Recall curves for multiple models
        """
        fig, ax = plt.subplots(figsize=(10, 8))
        
        colors = sns.color_palette('tab10', len(models_data))
        
        for i, (model_name, data) in enumerate(models_data.items()):
            y_true = data['y_true']
            y_scores = data['y_scores']
            
            precision, recall, _ = precision_recall_curve(y_true, y_scores)
            avg_precision = average_precision_score(y_true, y_scores)
            
            ax.plot(recall, precision, linewidth=2.5,
                   label=f'{model_name} (AP = {avg_precision:.3f})',
                   color=colors[i])
        
        ax.set_xlabel('Recall', fontsize=12)
        ax.set_ylabel('Precision', fontsize=12)
        ax.set_title('Precision-Recall Curves', fontsize=14, fontweight='bold')
        ax.legend(loc='lower left', fontsize=10)
        ax.grid(alpha=0.3)
        ax.set_xlim([-0.02, 1.02])
        ax.set_ylim([-0.02, 1.02])
        
        plt.tight_layout()
        
        if save_name:
            plt.savefig(f'{self.save_dir}/{save_name}', bbox_inches='tight', dpi=300)
        
        plt.show()
    
    def plot_feature_importance(self, feature_names, importances, top_n=20, save_name=None):
        """
        Plot feature importance
        
        Args:
            feature_names: List of feature names
            importances: Array of importance scores
            top_n: Number of top features to show
        """
        # Sort features by importance
        indices = np.argsort(importances)[::-1][:top_n]
        top_features = [feature_names[i] for i in indices]
        top_importances = importances[indices]
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(top_features)))
        bars = ax.barh(range(len(top_features)), top_importances, color=colors)
        
        ax.set_yticks(range(len(top_features)))
        ax.set_yticklabels(top_features)
        ax.set_xlabel('Importance Score', fontsize=12)
        ax.set_title(f'Top {top_n} Most Important Features', fontsize=14, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
        
        # Add value labels
        for i, (bar, val) in enumerate(zip(bars, top_importances)):
            ax.text(val, i, f' {val:.3f}', va='center', fontsize=8)
        
        plt.tight_layout()
        
        if save_name:
            plt.savefig(f'{self.save_dir}/{save_name}', bbox_inches='tight', dpi=300)
        
        plt.show()
    
    def plot_dimensionality_reduction(self, X, y, method='tsne', 
                                     n_components=2, sample_size=5000,
                                     save_name=None):
        """
        Visualize high-dimensional data in 2D/3D
        
        Args:
            X: Feature matrix
            y: Labels (binary: 0=normal, 1=anomaly)
            method: 'pca' or 'tsne'
            n_components: 2 or 3
            sample_size: Number of samples to plot
        """
        # Sample data if too large
        if len(X) > sample_size:
            indices = np.random.choice(len(X), sample_size, replace=False)
            X_sample = X[indices]
            y_sample = y[indices]
        else:
            X_sample = X
            y_sample = y
        
        # Apply dimensionality reduction
        if method == 'pca':
            reducer = PCA(n_components=n_components, random_state=42)
            X_reduced = reducer.fit_transform(X_sample)
            var_explained = reducer.explained_variance_ratio_
        elif method == 'tsne':
            reducer = TSNE(n_components=n_components, random_state=42, 
                          perplexity=min(30, len(X_sample)-1))
            X_reduced = reducer.fit_transform(X_sample)
            var_explained = None
        else:
            raise ValueError(f"Unknown method: {method}")
        
        # Plot
        if n_components == 2:
            fig, ax = plt.subplots(figsize=(10, 8))
            
            # Plot normal points
            mask_normal = (y_sample == 0)
            ax.scatter(X_reduced[mask_normal, 0], X_reduced[mask_normal, 1],
                      c='blue', label='Normal', alpha=0.5, s=20, edgecolors='none')
            
            # Plot anomaly points
            mask_anomaly = (y_sample == 1)
            ax.scatter(X_reduced[mask_anomaly, 0], X_reduced[mask_anomaly, 1],
                      c='red', label='Anomaly', alpha=0.7, s=30, edgecolors='black', linewidths=0.5)
            
            if var_explained is not None:
                ax.set_xlabel(f'{method.upper()}1 ({var_explained[0]:.1%} var)', fontsize=12)
                ax.set_ylabel(f'{method.upper()}2 ({var_explained[1]:.1%} var)', fontsize=12)
            else:
                ax.set_xlabel(f'{method.upper()}1', fontsize=12)
                ax.set_ylabel(f'{method.upper()}2', fontsize=12)
            
            ax.set_title(f'{method.upper()} Visualization of Network Traffic', 
                        fontsize=14, fontweight='bold')
            ax.legend(fontsize=11)
            ax.grid(alpha=0.3)
            
        elif n_components == 3:
            fig = plt.figure(figsize=(12, 9))
            ax = fig.add_subplot(111, projection='3d')
            
            mask_normal = (y_sample == 0)
            ax.scatter(X_reduced[mask_normal, 0], X_reduced[mask_normal, 1], X_reduced[mask_normal, 2],
                      c='blue', label='Normal', alpha=0.4, s=15)
            
            mask_anomaly = (y_sample == 1)
            ax.scatter(X_reduced[mask_anomaly, 0], X_reduced[mask_anomaly, 1], X_reduced[mask_anomaly, 2],
                      c='red', label='Anomaly', alpha=0.7, s=25, edgecolors='black', linewidths=0.5)
            
            ax.set_xlabel(f'{method.upper()}1', fontsize=11)
            ax.set_ylabel(f'{method.upper()}2', fontsize=11)
            ax.set_zlabel(f'{method.upper()}3', fontsize=11)
            ax.set_title(f'3D {method.upper()} Visualization', fontsize=14, fontweight='bold')
            ax.legend(fontsize=11)
        
        plt.tight_layout()
        
        if save_name:
            plt.savefig(f'{self.save_dir}/{save_name}', bbox_inches='tight', dpi=300)
        
        plt.show()
    
    def plot_confusion_matrix_detailed(self, y_true, y_pred, 
                                      class_names=['Normal', 'Attack'],
                                      save_name=None):
        """
        Plot detailed confusion matrix with percentages
        """
        cm = confusion_matrix(y_true, y_pred)
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Absolute counts
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                   xticklabels=class_names, yticklabels=class_names,
                   cbar_kws={'label': 'Count'})
        axes[0].set_ylabel('True Label', fontsize=12)
        axes[0].set_xlabel('Predicted Label', fontsize=12)
        axes[0].set_title('Confusion Matrix (Counts)', fontsize=13, fontweight='bold')
        
        # Normalized (percentages)
        sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='Greens', ax=axes[1],
                   xticklabels=class_names, yticklabels=class_names,
                   cbar_kws={'label': 'Percentage'})
        axes[1].set_ylabel('True Label', fontsize=12)
        axes[1].set_xlabel('Predicted Label', fontsize=12)
        axes[1].set_title('Confusion Matrix (Normalized)', fontsize=13, fontweight='bold')
        
        plt.tight_layout()
        
        if save_name:
            plt.savefig(f'{self.save_dir}/{save_name}', bbox_inches='tight', dpi=300)
        
        plt.show()
    
    def create_report_summary(self, results_dict, save_name='report_summary.png'):
        """
        Create a comprehensive one-page summary for the report
        """
        fig = plt.figure(figsize=(16, 12))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        models = list(results_dict.keys())
        colors = sns.color_palette('Set2', len(models))
        
        # 1. Performance comparison (top left)
        ax1 = fig.add_subplot(gs[0, :2])
        metrics = ['precision', 'recall', 'f1_score']
        x = np.arange(len(models))
        width = 0.25
        
        for i, metric in enumerate(metrics):
            values = [results_dict[m][metric] for m in models]
            ax1.bar(x + i*width, values, width, label=metric.replace('_', ' ').title(), alpha=0.8)
        
        ax1.set_ylabel('Score')
        ax1.set_title('Model Performance Comparison', fontweight='bold', fontsize=12)
        ax1.set_xticks(x + width)
        ax1.set_xticklabels(models, rotation=45, ha='right')
        ax1.legend()
        ax1.set_ylim([0, 1])
        ax1.grid(axis='y', alpha=0.3)
        
        # 2. Best model highlight (top right)
        ax2 = fig.add_subplot(gs[0, 2])
        ax2.axis('off')
        
        best_model = max(models, key=lambda m: results_dict[m]['f1_score'])
        best_f1 = results_dict[best_model]['f1_score']
        
        summary_text = f"""
        BEST MODEL
        
        Model: {best_model}
        F1-Score: {best_f1:.4f}
        Precision: {results_dict[best_model]['precision']:.4f}
        Recall: {results_dict[best_model]['recall']:.4f}
        FPR: {results_dict[best_model]['fpr']:.4f}
        """
        
        ax2.text(0.5, 0.5, summary_text, ha='center', va='center',
                fontsize=11, bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
        
        # 3-6. Individual model performance (middle row)
        for i, model in enumerate(models[:4]):  # Show up to 4 models
            ax = fig.add_subplot(gs[1, i if i < 3 else 0])
            
            metrics_values = [
                results_dict[model]['precision'],
                results_dict[model]['recall'],
                results_dict[model]['f1_score'],
                1 - results_dict[model]['fpr']
            ]
            
            categories = ['Prec', 'Rec', 'F1', '1-FPR']
            x_pos = np.arange(len(categories))
            
            bars = ax.bar(x_pos, metrics_values, color=colors[i], alpha=0.7)
            ax.set_ylim([0, 1])
            ax.set_xticks(x_pos)
            ax.set_xticklabels(categories, fontsize=9)
            ax.set_title(model, fontweight='bold', fontsize=10)
            ax.grid(axis='y', alpha=0.3)
            
            # Add value labels
            for bar, val in zip(bars, metrics_values):
                ax.text(bar.get_x() + bar.get_width()/2, val + 0.02,
                       f'{val:.3f}', ha='center', va='bottom', fontsize=8)
        
        # 7. Summary statistics table (bottom)
        ax7 = fig.add_subplot(gs[2, :])
        ax7.axis('off')
        
        table_data = []
        table_data.append(['Model', 'Precision', 'Recall', 'F1-Score', 'FPR', 'Rank'])
        
        # Sort models by F1-score
        sorted_models = sorted(models, key=lambda m: results_dict[m]['f1_score'], reverse=True)
        
        for rank, model in enumerate(sorted_models, 1):
            table_data.append([
                model,
                f"{results_dict[model]['precision']:.4f}",
                f"{results_dict[model]['recall']:.4f}",
                f"{results_dict[model]['f1_score']:.4f}",
                f"{results_dict[model]['fpr']:.4f}",
                str(rank)
            ])
        
        table = ax7.table(cellText=table_data, cellLoc='center', loc='center',
                         bbox=[0.1, 0.1, 0.8, 0.8])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        
        # Style header
        for i in range(6):
            table[(0, i)].set_facecolor('#4CAF50')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        # Highlight best model
        for i in range(6):
            table[(1, i)].set_facecolor('#FFEB3B')
        
        plt.suptitle('Anomaly Detection Performance Summary', 
                    fontsize=16, fontweight='bold', y=0.98)
        
        plt.savefig(f'{self.save_dir}/{save_name}', bbox_inches='tight', dpi=300)
        plt.show()
        
        print(f"✓ Report summary saved to {self.save_dir}/{save_name}")


# ============================================================================
# USAGE EXAMPLE
# ============================================================================

if __name__ == "__main__":
    print("Advanced Visualization Suite")
    print("Import and use in your analysis:")
    print()
    print("from advanced_visualizations import VisualizationSuite")
    print("viz = VisualizationSuite()")
    print("viz.plot_model_comparison(results_dict)")