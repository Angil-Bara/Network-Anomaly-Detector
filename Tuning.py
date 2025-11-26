"""
Hyperparameter Tuning Framework for Anomaly Detection Models
Includes grid search, random search, and automated optimization
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from itertools import product
import time
from tqdm import tqdm
import json

class HyperparameterTuner:
    """
    Automated hyperparameter tuning for anomaly detection models
    """
    
    def __init__(self, X_train, X_val, y_val, random_state=42):
        """
        Args:
            X_train: Training features (for fitting)
            X_val: Validation features (for evaluation)
            y_val: Validation labels (0=normal, 1=anomaly)
        """
        self.X_train = X_train
        self.X_val = X_val
        self.y_val = y_val
        self.random_state = random_state
        self.results = {}
        
    def tune_isolation_forest(self, param_grid=None, search_type='grid'):
        """
        Tune Isolation Forest hyperparameters
        
        Args:
            param_grid: Dictionary of parameters to search
            search_type: 'grid' or 'random'
        """
        print("\n" + "="*70)
        print("TUNING ISOLATION FOREST")
        print("="*70)
        
        if param_grid is None:
            param_grid = {
                'n_estimators': [50, 100, 200],
                'contamination': [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5],
                'max_features': [0.5, 0.75, 1.0],
                'max_samples': [0.5, 0.75, 1.0]
            }
        
        results = self._search_params(
            model_class=IsolationForest,
            param_grid=param_grid,
            search_type=search_type,
            model_name='IsolationForest'
        )
        
        self.results['isolation_forest'] = results
        return results
    
    def tune_one_class_svm(self, param_grid=None, search_type='grid'):
        """
        Tune One-Class SVM hyperparameters
        
        Note: SVM is slower, so we use fewer parameter combinations
        """
        print("\n" + "="*70)
        print("TUNING ONE-CLASS SVM")
        print("="*70)
        
        if param_grid is None:
            param_grid = {
                'nu': [0.05, 0.1, 0.15, 0.2, 0.25],
                'kernel': ['rbf', 'poly', 'sigmoid'],
                'gamma': ['scale', 'auto', 0.001, 0.01]
            }
        
        results = self._search_params(
            model_class=OneClassSVM,
            param_grid=param_grid,
            search_type=search_type,
            model_name='OneClassSVM',
            max_combinations=20  # Limit due to slow training
        )
        
        self.results['one_class_svm'] = results
        return results
    
    def tune_kmeans(self, param_grid=None):
        """
        Tune K-Means hyperparameters
        """
        print("\n" + "="*70)
        print("TUNING K-MEANS")
        print("="*70)
        
        if param_grid is None:
            param_grid = {
                'n_clusters': [2, 3, 4, 5, 8, 10],
                'init': ['k-means++', 'random'],
                'n_init': [10, 20, 50]
            }
        
        results = self._search_params(
            model_class=KMeans,
            param_grid=param_grid,
            search_type='grid',
            model_name='KMeans',
            clustering=True
        )
        
        self.results['kmeans'] = results
        return results
    
    def tune_dbscan(self, param_grid=None):
        """
        Tune DBSCAN hyperparameters
        """
        print("\n" + "="*70)
        print("TUNING DBSCAN")
        print("="*70)
        
        if param_grid is None:
            # Calculate eps range from data
            # import needed module
            from sklearn.neighbors import NearestNeighbors
            neighbors = NearestNeighbors(n_neighbors=5)
            neighbors.fit(self.X_train)
            distances, _ = neighbors.kneighbors(self.X_train)
            distances = np.sort(distances[:, -1])
            
            # Use percentiles for eps range
            eps_range = [
                np.percentile(distances, 50),
                np.percentile(distances, 75),
                np.percentile(distances, 90),
                np.percentile(distances, 95)
            ]
            
            param_grid = {
                'eps': eps_range,
                'min_samples': [3, 5, 10, 15, 20],
                'metric': ['euclidean', 'manhattan']
            }
        
        results = self._search_params(
            model_class=DBSCAN,
            param_grid=param_grid,
            search_type='grid',
            model_name='DBSCAN',
            clustering=True
        )
        
        self.results['dbscan'] = results
        return results
    
    def _search_params(self, model_class, param_grid, search_type, 
                      model_name, max_combinations=None, clustering=False):
        """
        Generic parameter search function
        """
        # Generate parameter combinations
        param_names = list(param_grid.keys())
        param_values = list(param_grid.values())
        
        if search_type == 'grid':
            combinations = list(product(*param_values))
        else:  # random
            # Generate random combinations
            n_combinations = max_combinations or 20
            combinations = []
            for _ in range(n_combinations):
                combo = [np.random.choice(vals) for vals in param_values]
                combinations.append(tuple(combo))
        
        # Limit combinations if specified
        if max_combinations and len(combinations) > max_combinations:
            combinations = np.random.choice(
                len(combinations), 
                size=max_combinations, 
                replace=False
            )
            combinations = [combinations[i] for i in combinations]
        
        print(f"Testing {len(combinations)} parameter combinations...")
        
        results_list = []
        best_f1 = 0
        best_params = None
        best_model = None
        
        # Test each combination
        for combo in tqdm(combinations, desc="Testing combinations"):
            params = dict(zip(param_names, combo))
            
            try:
                # Add random state if applicable
                if 'random_state' in model_class.__init__.__code__.co_varnames:
                    params['random_state'] = self.random_state
                
                # Train model
                start_time = time.time()
                model = model_class(**params)
                model.fit(self.X_train)
                train_time = time.time() - start_time
                
                # Make predictions
                if clustering:
                    y_pred = self._predict_clustering(model, model_name)
                else:
                    y_pred = model.predict(self.X_val)
                    # Convert to 0/1 (1=anomaly, -1=normal → 0=normal, 1=anomaly)
                    y_pred = (y_pred == -1).astype(int)
                
                # Evaluate
                metrics = self._calculate_metrics(y_pred)
                
                # Store results
                result = {
                    **params,
                    **metrics,
                    'train_time': train_time
                }
                results_list.append(result)
                
                # Track best model
                if metrics['f1_score'] > best_f1:
                    best_f1 = metrics['f1_score']
                    best_params = params
                    best_model = model
                
            except Exception as e:
                print(f"  ⚠ Error with params {params}: {e}")
                continue
        
        # Convert to DataFrame
        results_df = pd.DataFrame(results_list)
        results_df = results_df.sort_values('f1_score', ascending=False)
        
        print(f"\n{'='*70}")
        print(f"BEST PARAMETERS FOR {model_name.upper()}")
        print(f"{'='*70}")
        print(f"Parameters: {best_params}")
        print(f"F1-Score: {best_f1:.4f}")
        print(f"\nTop 5 Configurations:")
        print(results_df.head()[['f1_score', 'precision', 'recall', 'train_time']])
        
        return {
            'best_params': best_params,
            'best_model': best_model,
            'best_f1': best_f1,
            'all_results': results_df
        }
    
    def _predict_clustering(self, model, model_name):
        """Make predictions for clustering models"""
        if model_name == 'KMeans':
            # Use distance to nearest cluster center
            labels = model.predict(self.X_val)
            distances = model.transform(self.X_val)
            min_distances = distances.min(axis=1)
            threshold = np.percentile(min_distances, 80)
            y_pred = (min_distances > threshold).astype(int)
        
        elif model_name == 'DBSCAN':
            # Points labeled as -1 are outliers
            labels = model.fit_predict(self.X_val)
            y_pred = (labels == -1).astype(int)
        
        return y_pred
    
    def _calculate_metrics(self, y_pred):
        """Calculate evaluation metrics"""
        precision = precision_score(self.y_val, y_pred, zero_division=0)
        recall = recall_score(self.y_val, y_pred, zero_division=0)
        f1 = f1_score(self.y_val, y_pred, zero_division=0)
        
        # Calculate FPR
        tn = ((y_pred == 0) & (self.y_val == 0)).sum()
        fp = ((y_pred == 1) & (self.y_val == 0)).sum()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        
        return {
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'fpr': fpr
        }
    
    def plot_tuning_results(self, model_name='isolation_forest', 
                           param_name=None, metric='f1_score'):
        """
        Visualize hyperparameter tuning results
        
        Args:
            model_name: Which model's results to plot
            param_name: Specific parameter to analyze (None = all)
            metric: Metric to plot ('f1_score', 'precision', 'recall', 'fpr')
        """
        if model_name not in self.results:
            print(f"⚠ No results for {model_name}")
            return
        
        results_df = self.results[model_name]['all_results']
        
        if param_name:
            # Plot single parameter
            self._plot_single_param(results_df, param_name, metric, model_name)
        else:
            # Plot all parameters
            self._plot_all_params(results_df, metric, model_name)
    
    def _plot_single_param(self, results_df, param_name, metric, model_name):
        """Plot effect of single parameter"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Group by parameter value
        grouped = results_df.groupby(param_name)[metric].agg(['mean', 'std'])
        
        x = grouped.index
        y = grouped['mean']
        yerr = grouped['std']
        
        ax.errorbar(x, y, yerr=yerr, marker='o', capsize=5, linewidth=2)
        ax.set_xlabel(param_name, fontsize=12)
        ax.set_ylabel(metric.replace('_', ' ').title(), fontsize=12)
        ax.set_title(f'{model_name.upper()}: {param_name} vs {metric}', 
                    fontsize=14, fontweight='bold')
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def _plot_all_params(self, results_df, metric, model_name):
        """Plot effect of all parameters"""
        numeric_cols = results_df.select_dtypes(include=[np.number]).columns
        param_cols = [col for col in numeric_cols 
                     if col not in ['precision', 'recall', 'f1_score', 'fpr', 'train_time']]
        
        n_params = len(param_cols)
        if n_params == 0:
            print("⚠ No numeric parameters to plot")
            return
        
        fig, axes = plt.subplots(1, min(n_params, 4), figsize=(16, 4))
        if n_params == 1:
            axes = [axes]
        
        for i, param in enumerate(param_cols[:4]):
            grouped = results_df.groupby(param)[metric].agg(['mean', 'std'])
            
            axes[i].errorbar(grouped.index, grouped['mean'], 
                           yerr=grouped['std'], marker='o', capsize=5)
            axes[i].set_xlabel(param, fontsize=10)
            axes[i].set_ylabel(metric.replace('_', ' ').title(), fontsize=10)
            axes[i].grid(alpha=0.3)
        
        fig.suptitle(f'{model_name.upper()}: Parameter Effects on {metric}',
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.show()
    
    def plot_comparison(self):
        """Compare best results across all models"""
        if not self.results:
            print("⚠ No tuning results available")
            return
        
        comparison_data = []
        for model_name, results in self.results.items():
            comparison_data.append({
                'model': model_name,
                'f1_score': results['best_f1'],
                'precision': results['all_results'].iloc[0]['precision'],
                'recall': results['all_results'].iloc[0]['recall'],
                'fpr': results['all_results'].iloc[0]['fpr'],
                'train_time': results['all_results'].iloc[0]['train_time']
            })
        
        df = pd.DataFrame(comparison_data)
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Plot 1: Performance metrics
        metrics = ['precision', 'recall', 'f1_score']
        df.set_index('model')[metrics].plot(kind='bar', ax=axes[0], rot=45)
        axes[0].set_title('Model Performance Comparison (Best Params)', 
                         fontsize=12, fontweight='bold')
        axes[0].set_ylabel('Score')
        axes[0].legend(['Precision', 'Recall', 'F1-Score'])
        axes[0].set_ylim([0, 1])
        axes[0].grid(axis='y', alpha=0.3)
        
        # Plot 2: Training time
        df.plot(x='model', y='train_time', kind='bar', ax=axes[1], 
               color='coral', rot=45, legend=False)
        axes[1].set_title('Training Time Comparison', fontsize=12, fontweight='bold')
        axes[1].set_ylabel('Time (seconds)')
        axes[1].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def save_results(self, filepath='tuning_results.json'):
        """Save tuning results to file"""
        save_data = {}
        for model_name, results in self.results.items():
            save_data[model_name] = {
                'best_params': results['best_params'],
                'best_f1': float(results['best_f1']),
                'all_results': results['all_results'].to_dict('records')
            }
        
        with open(filepath, 'w') as f:
            json.dump(save_data, f, indent=2)
        
        print(f"✓ Results saved to {filepath}")
    
    def get_best_model(self, model_name):
        """Retrieve the best trained model"""
        if model_name not in self.results:
            print(f"⚠ No results for {model_name}")
            return None
        
        return self.results[model_name]['best_model']


# ============================================================================
# USAGE EXAMPLE
# ============================================================================

def example_tuning_workflow(X_train, X_val, y_val):
    """
    Complete hyperparameter tuning workflow
    """
    print("\n" + "="*70)
    print("HYPERPARAMETER TUNING WORKFLOW")
    print("="*70)
    
    # Initialize tuner
    tuner = HyperparameterTuner(X_train, X_val, y_val)
    
    # Tune Isolation Forest
    print("\n[1/3] Tuning Isolation Forest...")
    if_results = tuner.tune_isolation_forest(search_type='grid')
    
    # Tune One-Class SVM (fewer combinations due to speed)
    print("\n[2/3] Tuning One-Class SVM...")
    svm_results = tuner.tune_one_class_svm(search_type='random')
    
    # Tune K-Means
    print("\n[3/3] Tuning K-Means...")
    kmeans_results = tuner.tune_kmeans()
    
    # Plot comparison
    tuner.plot_comparison()
    
    # Save results
    tuner.save_results('hyperparameter_tuning_results.json')
    
    # Return best models
    return {
        'isolation_forest': tuner.get_best_model('isolation_forest'),
        'one_class_svm': tuner.get_best_model('one_class_svm'),
        'kmeans': tuner.get_best_model('kmeans'),
        'tuner': tuner
    }


if __name__ == "__main__":
    print("Hyperparameter Tuning Framework")
    print("Import and use with your preprocessed data:")
    print()
    print("from hyperparameter_tuning import HyperparameterTuner")
    print("tuner = HyperparameterTuner(X_train, X_val, y_val)")
    print("results = tuner.tune_isolation_forest()")