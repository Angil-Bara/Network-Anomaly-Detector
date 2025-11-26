"""
Network Traffic Anomaly Detection (Starter Implementation)

This script provides a complete pipeline for anomaly detection in network traffic
using the NSL-KDD dataset with multiple algorithms.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.metrics import (classification_report, confusion_matrix, 
                             roc_auc_score, roc_curve, precision_recall_curve,
                             f1_score, accuracy_score)
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)

class NetworkAnomalyDetector:
    """
    Main class for network traffic anomaly detection
    """
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.pca = None
        self.models = {}
        self.results = {}
        
    def load_cicids2017(self, filepath):
        """
        Load CICIDS2017 dataset
        
        Download from: 
        - https://www.kaggle.com/datasets/dhoogla/cicids2017
        - https://www.unb.ca/cic/datasets/ids-2017.html
        
        Expected: CSV files with ~80 columns including 'Label' column
        """
        try:
            df = pd.read_csv(filepath)
            
            # Clean column names (remove extra spaces)
            df.columns = df.columns.str.strip()
            
            # Handle common CICIDS2017 issues
            # Remove rows with infinity values
            df = df.replace([np.inf, -np.inf], np.nan)
            df = df.dropna()
            
            # Standardize label column name
            if ' Label' in df.columns:
                df.rename(columns={' Label': 'Label'}, inplace=True)
            
            print(f"✓ CICIDS2017 loaded: {df.shape[0]} records, {df.shape[1]} features")
            print(f"✓ Attack types: {df['Label'].value_counts().to_dict()}")
            
            return df
            
        except FileNotFoundError:
            print("⚠ CICIDS2017 file not found. Creating synthetic data for demonstration...")
            print("   Download from: https://www.kaggle.com/datasets/dhoogla/cicids2017")
            return self._create_synthetic_data()
        except Exception as e:
            print(f"⚠ Error loading CICIDS2017: {e}")
            print("   Creating synthetic data instead...")
            return self._create_synthetic_data()
    
    def load_nsl_kdd(self, filepath):
        """
        DEPRECATED: NSL-KDD is from 2009. Use load_cicids2017() instead.
        Kept for backward compatibility.
        """
        print("⚠ WARNING: NSL-KDD dataset is deprecated (2009)")
        print("   Recommend using CICIDS2017 instead: load_cicids2017()")
        
        # NSL-KDD column names
        columns = [
            'duration', 'protocol_type', 'service', 'flag', 'src_bytes',
            'dst_bytes', 'land', 'wrong_fragment', 'urgent', 'hot',
            'num_failed_logins', 'logged_in', 'num_compromised', 'root_shell',
            'su_attempted', 'num_root', 'num_file_creations', 'num_shells',
            'num_access_files', 'num_outbound_cmds', 'is_host_login',
            'is_guest_login', 'count', 'srv_count', 'serror_rate',
            'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate', 'same_srv_rate',
            'diff_srv_rate', 'srv_diff_host_rate', 'dst_host_count',
            'dst_host_srv_count', 'dst_host_same_srv_rate',
            'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
            'dst_host_srv_diff_host_rate', 'dst_host_serror_rate',
            'dst_host_srv_serror_rate', 'dst_host_rerror_rate',
            'dst_host_srv_rerror_rate', 'label', 'difficulty'
        ]
        
        try:
            df = pd.read_csv(filepath, names=columns)
            print(f"✓ Dataset loaded: {df.shape[0]} records, {df.shape[1]} features")
            return df
        except FileNotFoundError:
            print("⚠ Dataset file not found. Creating synthetic data for demonstration...")
            return self._create_synthetic_data()
    
    def _create_synthetic_data(self, n_samples=10000):
        """Create synthetic network traffic data for testing"""
        np.random.seed(self.random_state)
        
        # Normal traffic (80%)
        n_normal = int(n_samples * 0.8)
        normal_data = {
            'duration': np.random.exponential(10, n_normal),
            'src_bytes': np.random.normal(1000, 500, n_normal),
            'dst_bytes': np.random.normal(800, 400, n_normal),
            'count': np.random.poisson(5, n_normal),
            'srv_count': np.random.poisson(4, n_normal),
            'serror_rate': np.random.beta(1, 10, n_normal),
            'same_srv_rate': np.random.beta(8, 2, n_normal),
            'label': ['normal'] * n_normal
        }
        
        # Anomalous traffic (20%)
        n_anomaly = n_samples - n_normal
        anomaly_types = ['DoS', 'Probe', 'R2L', 'U2R']
        anomaly_data = {
            'duration': np.random.exponential(50, n_anomaly),
            'src_bytes': np.random.normal(5000, 2000, n_anomaly),
            'dst_bytes': np.random.normal(100, 50, n_anomaly),
            'count': np.random.poisson(20, n_anomaly),
            'srv_count': np.random.poisson(15, n_anomaly),
            'serror_rate': np.random.beta(5, 2, n_anomaly),
            'same_srv_rate': np.random.beta(2, 8, n_anomaly),
            'label': np.random.choice(anomaly_types, n_anomaly)
        }
        
        df_normal = pd.DataFrame(normal_data)
        df_anomaly = pd.DataFrame(anomaly_data)
        df = pd.concat([df_normal, df_anomaly], ignore_index=True)
        
        print(f"✓ Synthetic dataset created: {df.shape[0]} records")
        return df.sample(frac=1, random_state=self.random_state).reset_index(drop=True)
    
    def preprocess_data(self, df, test_size=0.3):
        """
        Preprocess network traffic data
        """
        print("\n--- Data Preprocessing ---")
        
        # Separate features and labels
        X = df.drop(['label'], axis=1, errors='ignore')
        if 'difficulty' in X.columns:
            X = X.drop(['difficulty'], axis=1)
        
        # Handle categorical features
        categorical_cols = X.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
        
        # Create binary labels (normal=0, attack=1)
        if 'label' in df.columns:
            y = (df['label'] != 'normal').astype(int)
        else:
            y = None
        
        # Split data
        split_idx = int(len(X) * (1 - test_size))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train = y[:split_idx] if y is not None else None
        y_test = y[split_idx:] if y is not None else None
        
        # Normalize features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        print(f"✓ Training set: {X_train.shape[0]} samples")
        print(f"✓ Test set: {X_test.shape[0]} samples")
        if y is not None:
            print(f"✓ Anomaly ratio - Train: {y_train.mean():.2%}, Test: {y_test.mean():.2%}")
        
        return X_train_scaled, X_test_scaled, y_train, y_test, X_train.columns
    
    def apply_pca(self, X_train, X_test, n_components=10):
        """Apply PCA for dimensionality reduction"""
        self.pca = PCA(n_components=n_components, random_state=self.random_state)
        X_train_pca = self.pca.fit_transform(X_train)
        X_test_pca = self.pca.transform(X_test)
        
        variance_explained = self.pca.explained_variance_ratio_.sum()
        print(f"\n✓ PCA: {n_components} components explain {variance_explained:.2%} of variance")
        
        return X_train_pca, X_test_pca
    
    def train_isolation_forest(self, X_train, contamination=0.576):
        """Train Isolation Forest model"""
        print("\n--- Training Isolation Forest ---")
        model = IsolationForest(
            contamination=contamination,
            random_state=self.random_state,
            n_estimators=100
        )
        model.fit(X_train)
        self.models['isolation_forest'] = model
        print("✓ Isolation Forest trained")
        return model
    
    def train_one_class_svm(self, X_train, nu=0.2):
        """Train One-Class SVM model"""
        print("\n--- Training One-Class SVM ---")
        model = OneClassSVM(nu=nu, kernel='rbf', gamma='auto')
        model.fit(X_train)
        self.models['one_class_svm'] = model
        print("✓ One-Class SVM trained")
        return model
    
    def train_kmeans(self, X_train, n_clusters=2):
        """Train K-Means clustering"""
        print("\n--- Training K-Means ---")
        model = KMeans(n_clusters=n_clusters, random_state=self.random_state, n_init=10)
        model.fit(X_train)
        self.models['kmeans'] = model
        print("✓ K-Means trained")
        return model
    
    def train_dbscan(self, X_train, eps=0.5, min_samples=5):
        """Train DBSCAN clustering"""
        print("\n--- Training DBSCAN ---")
        model = DBSCAN(eps=eps, min_samples=min_samples)
        model.fit(X_train)
        self.models['dbscan'] = model
        print(f"✓ DBSCAN trained - Found {len(set(model.labels_)) - (1 if -1 in model.labels_ else 0)} clusters")
        return model
    
    def predict_anomalies(self, model_name, X_test):
        """Make predictions with specified model"""
        model = self.models[model_name]
        
        if model_name in ['isolation_forest', 'one_class_svm']:
            # Returns 1 for inliers, -1 for outliers
            predictions = model.predict(X_test)
            # Convert to 0 for normal, 1 for anomaly
            anomaly_scores = (predictions == -1).astype(int)
        elif model_name == 'kmeans':
            # Use distance to nearest cluster center as anomaly score
            distances = model.transform(X_test).min(axis=1)
            threshold = np.percentile(distances, 80)
            anomaly_scores = (distances > threshold).astype(int)
        elif model_name == 'dbscan':
            # Points labeled as -1 are outliers
            labels = model.fit_predict(X_test)
            anomaly_scores = (labels == -1).astype(int)
        
        return anomaly_scores
    
    def evaluate_model(self, model_name, y_pred, y_true):
        """Evaluate model performance"""
        if y_true is None:
            print(f"\n⚠ No ground truth labels available for {model_name}")
            return None
        
        accuracy = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)
        
        # Calculate metrics
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        
        results = {
            'model': model_name,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'fpr': fpr,
            'tp': tp,
            'fp': fp,
            'tn': tn,
            'fn': fn
        }
        
        self.results[model_name] = results
        
        print(f"\n--- {model_name.upper()} Results ---")
        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1-Score:  {f1:.4f}")
        print(f"FPR:       {fpr:.4f}")
        print(f"Confusion Matrix: TP={tp}, FP={fp}, TN={tn}, FN={fn}")
        
        return results
    
    def plot_comparison(self):
        """Plot comparison of all models"""
        if not self.results:
            print("⚠ No results to plot")
            return
        
        df_results = pd.DataFrame(self.results).T
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot 1: Precision, Recall, F1-Score
        metrics = ['precision', 'recall', 'f1_score']
        df_results[metrics].plot(kind='bar', ax=axes[0], rot=45)
        axes[0].set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
        axes[0].set_ylabel('Score')
        axes[0].set_xlabel('Model')
        axes[0].legend(['Precision', 'Recall', 'F1-Score'])
        axes[0].set_ylim([0, 1])
        axes[0].grid(axis='y', alpha=0.3)
        
        # Plot 2: False Positive Rate
        df_results['fpr'].plot(kind='bar', ax=axes[1], color='coral', rot=45)
        axes[1].set_title('False Positive Rate', fontsize=14, fontweight='bold')
        axes[1].set_ylabel('FPR')
        axes[1].set_xlabel('Model')
        axes[1].set_ylim([0, 1])
        axes[1].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        return fig
    
    def visualize_pca(self, X_pca, y_true, title="PCA Visualization"):
        """Visualize data in 2D PCA space"""
        if X_pca.shape[1] < 2:
            print("⚠ Need at least 2 PCA components for visualization")
            return
        
        plt.figure(figsize=(10, 6))
        
        if y_true is not None:
            scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], 
                                c=y_true, cmap='coolwarm', 
                                alpha=0.6, s=20)
            plt.colorbar(scatter, label='Class (0=Normal, 1=Anomaly)')
        else:
            plt.scatter(X_pca[:, 0], X_pca[:, 1], alpha=0.6, s=20)
        
        plt.xlabel(f'PC1 ({self.pca.explained_variance_ratio_[0]:.2%} variance)')
        plt.ylabel(f'PC2 ({self.pca.explained_variance_ratio_[1]:.2%} variance)')
        plt.title(title, fontsize=14, fontweight='bold')
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()


# ============================================================================
# MAIN EXECUTION PIPELINE
# ============================================================================

def main():
    """Main execution pipeline"""
    print("="*70)
    print("NETWORK TRAFFIC ANOMALY DETECTION")
    print("="*70)
    
    # Initialize detector
    detector = NetworkAnomalyDetector(random_state=42)
    
    # Load data (using synthetic data for demonstration)
    # For real data, use: df = detector.load_nsl_kdd('KDDTrain+.txt')
    df = detector.load_nsl_kdd('KDDTrain+.txt')
    
    # Preprocess
    X_train, X_test, y_train, y_test, feature_names = detector.preprocess_data(df)
    
    # Apply PCA
    X_train_pca, X_test_pca = detector.apply_pca(X_train, X_test, n_components=10)
    
    # Visualize PCA space
    detector.visualize_pca(X_test_pca[:1000], y_test[:1000] if y_test is not None else None,
                          "Network Traffic in PCA Space")
    
    # Train models
    detector.train_isolation_forest(X_train, contamination=0.576)
    detector.train_one_class_svm(X_train, nu=0.2)
    detector.train_kmeans(X_train, n_clusters=2)
    
    # Make predictions and evaluate
    for model_name in ['isolation_forest', 'one_class_svm', 'kmeans']:
        y_pred = detector.predict_anomalies(model_name, X_test)
        detector.evaluate_model(model_name, y_pred, y_test)
    
    # Plot comparison
    detector.plot_comparison()
    
    print("\n" + "="*70)
    print("✓ ANALYSIS COMPLETE")
    print("="*70)
    
    return detector

if __name__ == "__main__":
    detector = main()