"""
Network Traffic Anomaly Detection

This script provides a complete pipeline for anomaly detection in network traffic
using the CICIDS2017 dataset with multiple algorithms.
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
from sklearn.model_selection import train_test_split
import os
import warnings
warnings.filterwarnings('ignore')

sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)


class DatasetPresets:
    """Predefined dataset configurations for different use cases"""
    
    @staticmethod
    def quick_test():
        """Small sample for quick testing"""
        return {
            'description': 'Quick test with small samples',
            'files': ['Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv'],
            'sample_per_file': 5000
        }
    
    @staticmethod
    def single_day():
        """Single day of traffic"""
        return {
            'description': 'Single day (Friday) traffic data',
            'files': [
                'Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv',
                'Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv',
                'Friday-WorkingHours-Morning.pcap_ISCX.csv'
            ],
            'sample_per_file': 20000
        }
    
    @staticmethod
    def multi_attack():
        """Multiple attack types"""
        return {
            'description': 'Multiple attack types across days',
            'files': [
                'Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv',
                'Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv',
                'Wednesday-workingHours.pcap_ISCX.csv',
                'Tuesday-WorkingHours.pcap_ISCX.csv'
            ],
            'sample_per_file': 25000
        }
    
    @staticmethod
    def full_dataset():
        """Full dataset (all files)"""
        return {
            'description': 'Complete CICIDS2017 dataset',
            'files': [
                'Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv',
                'Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv',
                'Friday-WorkingHours-Morning.pcap_ISCX.csv',
                'Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv',
                'Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv',
                'Wednesday-workingHours.pcap_ISCX.csv',
                'Tuesday-WorkingHours.pcap_ISCX.csv',
                'Monday-WorkingHours.pcap_ISCX.csv'
            ],
            'sample_per_file': None  # Use all data
        }


class DatasetManager:
    """Manages loading and preprocessing of CICIDS2017 dataset"""
    
    def __init__(self, data_dir='./data', cache_dir='./cache'):
        self.data_dir = data_dir
        self.cache_dir = cache_dir
        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(cache_dir, exist_ok=True)
    
    def load_cicids2017_multi(self, file_list, sample_per_file=None, use_cache=True):
        """
        Load multiple CICIDS2017 CSV files
        
        Args:
            file_list: List of CSV filenames
            sample_per_file: Number of samples per file (None = all)
            use_cache: Whether to use cached data
        
        Returns:
            df: Combined DataFrame
            stats: Loading statistics
        """
        print(f"\n{'='*70}")
        print("LOADING CICIDS2017 DATASET")
        print(f"{'='*70}")
        
        all_dfs = []
        stats = {'files_loaded': 0, 'total_records': 0, 'errors': []}
        
        for filename in file_list:
            filepath = os.path.join(self.data_dir, filename)
            
            if not os.path.exists(filepath):
                # Try alternative paths
                alt_paths = [
                    filename,
                    os.path.join('./data', filename),
                    os.path.join('../data', filename)
                ]
                found = False
                for alt in alt_paths:
                    if os.path.exists(alt):
                        filepath = alt
                        found = True
                        break
                
                if not found:
                    print(f"  ⚠ File not found: {filename}")
                    stats['errors'].append(f"File not found: {filename}")
                    continue
            
            try:
                print(f"  Loading: {filename}...")
                df = pd.read_csv(filepath, low_memory=False)
                
                # Clean column names
                df.columns = df.columns.str.strip()
                
                # Standardize label column
                if ' Label' in df.columns:
                    df.rename(columns={' Label': 'Label'}, inplace=True)
                
                # Sample if requested
                if sample_per_file and len(df) > sample_per_file:
                    df = df.sample(n=sample_per_file, random_state=42)
                
                all_dfs.append(df)
                stats['files_loaded'] += 1
                stats['total_records'] += len(df)
                print(f"    ✓ Loaded {len(df):,} records")
                
            except Exception as e:
                print(f"    ✗ Error loading {filename}: {e}")
                stats['errors'].append(f"{filename}: {e}")
        
        if not all_dfs:
            print("\n⚠ No files loaded. Creating synthetic data...")
            return self._create_synthetic_data(), stats
        
        # Combine all DataFrames
        df = pd.concat(all_dfs, ignore_index=True)
        
        # Clean data
        df = self._clean_dataframe(df)
        
        print(f"\n✓ Dataset loaded successfully!")
        print(f"  Total records: {len(df):,}")
        print(f"  Total features: {len(df.columns)}")
        print(f"  Files loaded: {stats['files_loaded']}/{len(file_list)}")
        
        return df, stats
    
    def _clean_dataframe(self, df):
        """Clean and prepare DataFrame"""
        # Remove infinity values
        df = df.replace([np.inf, -np.inf], np.nan)
        
        # Drop rows with NaN values
        initial_len = len(df)
        df = df.dropna()
        dropped = initial_len - len(df)
        
        if dropped > 0:
            print(f"  Dropped {dropped:,} rows with missing/infinite values")
        
        # Remove duplicate rows
        initial_len = len(df)
        df = df.drop_duplicates()
        dropped = initial_len - len(df)
        
        if dropped > 0:
            print(f"  Dropped {dropped:,} duplicate rows")
        
        return df
    # Test out synthetic data
    def _create_synthetic_data(self, n_samples=10000):
        """Create synthetic network traffic data for testing (with many features)"""
        np.random.seed(42)
        
        n_normal = int(n_samples * 0.8)
        n_anomaly = n_samples - n_normal
        
        # Normal traffic - expanded features to match CICIDS2017 structure
        normal_data = {
            'Flow Duration': np.random.exponential(10000, n_normal),
            'Total Fwd Packets': np.random.poisson(10, n_normal),
            'Total Backward Packets': np.random.poisson(8, n_normal),
            'Total Length of Fwd Packets': np.random.normal(5000, 2000, n_normal),
            'Total Length of Bwd Packets': np.random.normal(4000, 1500, n_normal),
            'Fwd Packet Length Max': np.random.normal(1500, 500, n_normal),
            'Fwd Packet Length Min': np.random.normal(50, 20, n_normal),
            'Fwd Packet Length Mean': np.random.normal(500, 200, n_normal),
            'Fwd Packet Length Std': np.random.normal(300, 100, n_normal),
            'Bwd Packet Length Max': np.random.normal(1200, 400, n_normal),
            'Bwd Packet Length Min': np.random.normal(40, 15, n_normal),
            'Bwd Packet Length Mean': np.random.normal(400, 150, n_normal),
            'Bwd Packet Length Std': np.random.normal(250, 80, n_normal),
            'Flow Bytes/s': np.random.normal(50000, 20000, n_normal),
            'Flow Packets/s': np.random.normal(100, 50, n_normal),
            'Flow IAT Mean': np.random.exponential(1000, n_normal),
            'Flow IAT Std': np.random.exponential(500, n_normal),
            'Flow IAT Max': np.random.exponential(5000, n_normal),
            'Flow IAT Min': np.random.exponential(10, n_normal),
            'Fwd IAT Total': np.random.exponential(8000, n_normal),
            'Fwd IAT Mean': np.random.exponential(800, n_normal),
            'Fwd IAT Std': np.random.exponential(400, n_normal),
            'Fwd IAT Max': np.random.exponential(4000, n_normal),
            'Fwd IAT Min': np.random.exponential(8, n_normal),
            'Bwd IAT Total': np.random.exponential(7000, n_normal),
            'Bwd IAT Mean': np.random.exponential(700, n_normal),
            'Bwd IAT Std': np.random.exponential(350, n_normal),
            'Bwd IAT Max': np.random.exponential(3500, n_normal),
            'Bwd IAT Min': np.random.exponential(7, n_normal),
            'Fwd PSH Flags': np.random.binomial(1, 0.3, n_normal),
            'Bwd PSH Flags': np.random.binomial(1, 0.2, n_normal),
            'Fwd URG Flags': np.random.binomial(1, 0.01, n_normal),
            'Bwd URG Flags': np.random.binomial(1, 0.01, n_normal),
            'Fwd Header Length': np.random.normal(200, 50, n_normal),
            'Bwd Header Length': np.random.normal(180, 45, n_normal),
            'Fwd Packets/s': np.random.normal(50, 25, n_normal),
            'Bwd Packets/s': np.random.normal(40, 20, n_normal),
            'Min Packet Length': np.random.normal(40, 15, n_normal),
            'Max Packet Length': np.random.normal(1500, 500, n_normal),
            'Packet Length Mean': np.random.normal(450, 180, n_normal),
            'Packet Length Std': np.random.normal(280, 90, n_normal),
            'Packet Length Variance': np.random.exponential(80000, n_normal),
            'FIN Flag Count': np.random.poisson(1, n_normal),
            'SYN Flag Count': np.random.poisson(1, n_normal),
            'RST Flag Count': np.random.poisson(0.1, n_normal),
            'PSH Flag Count': np.random.poisson(2, n_normal),
            'ACK Flag Count': np.random.poisson(5, n_normal),
            'URG Flag Count': np.random.poisson(0.01, n_normal),
            'CWE Flag Count': np.random.poisson(0.01, n_normal),
            'ECE Flag Count': np.random.poisson(0.01, n_normal),
            'Down/Up Ratio': np.random.normal(1.0, 0.3, n_normal),
            'Average Packet Size': np.random.normal(450, 180, n_normal),
            'Avg Fwd Segment Size': np.random.normal(500, 200, n_normal),
            'Avg Bwd Segment Size': np.random.normal(400, 150, n_normal),
            'Fwd Avg Bytes/Bulk': np.random.exponential(100, n_normal),
            'Fwd Avg Packets/Bulk': np.random.exponential(1, n_normal),
            'Fwd Avg Bulk Rate': np.random.exponential(10, n_normal),
            'Bwd Avg Bytes/Bulk': np.random.exponential(80, n_normal),
            'Bwd Avg Packets/Bulk': np.random.exponential(0.8, n_normal),
            'Bwd Avg Bulk Rate': np.random.exponential(8, n_normal),
            'Subflow Fwd Packets': np.random.poisson(10, n_normal),
            'Subflow Fwd Bytes': np.random.normal(5000, 2000, n_normal),
            'Subflow Bwd Packets': np.random.poisson(8, n_normal),
            'Subflow Bwd Bytes': np.random.normal(4000, 1500, n_normal),
            'Init_Win_bytes_forward': np.random.normal(8000, 2000, n_normal),
            'Init_Win_bytes_backward': np.random.normal(7000, 1800, n_normal),
            'act_data_pkt_fwd': np.random.poisson(5, n_normal),
            'min_seg_size_forward': np.random.normal(20, 5, n_normal),
            'Active Mean': np.random.exponential(500, n_normal),
            'Active Std': np.random.exponential(250, n_normal),
            'Active Max': np.random.exponential(2500, n_normal),
            'Active Min': np.random.exponential(5, n_normal),
            'Idle Mean': np.random.exponential(10000, n_normal),
            'Idle Std': np.random.exponential(5000, n_normal),
            'Idle Max': np.random.exponential(50000, n_normal),
            'Idle Min': np.random.exponential(100, n_normal),
            'Label': ['BENIGN'] * n_normal
        }
        
        # Anomaly traffic - different distributions
        anomaly_types = ['DDoS', 'PortScan', 'Bot', 'Infiltration']
        anomaly_data = {}
        for key in normal_data.keys():
            if key == 'Label':
                anomaly_data[key] = np.random.choice(anomaly_types, n_anomaly)
            else:
                # Create anomalous patterns (generally higher/different values)
                normal_vals = normal_data[key]
                if isinstance(normal_vals[0], (int, np.integer)):
                    anomaly_data[key] = np.random.poisson(np.mean(normal_vals) * 3, n_anomaly)
                else:
                    anomaly_data[key] = np.random.normal(
                        np.mean(normal_vals) * 2.5, 
                        np.std(normal_vals) * 1.5, 
                        n_anomaly
                    )
        
        df_normal = pd.DataFrame(normal_data)
        df_anomaly = pd.DataFrame(anomaly_data)
        df = pd.concat([df_normal, df_anomaly], ignore_index=True)
        
        # Ensure no negative values for features that should be positive
        for col in df.columns:
            if col != 'Label' and df[col].dtype in ['float64', 'int64']:
                df[col] = df[col].abs()
        
        print(f"✓ Synthetic dataset created: {len(df):,} records, {len(df.columns)} features")
        return df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    def analyze_dataset(self, df):
        """Print dataset analysis"""
        print(f"\n{'='*70}")
        print("DATASET ANALYSIS")
        print(f"{'='*70}")
        
        print(f"\nShape: {df.shape[0]:,} rows × {df.shape[1]} columns")
        print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        
        if 'Label' in df.columns:
            print(f"\nLabel Distribution:")
            label_counts = df['Label'].value_counts()
            for label, count in label_counts.items():
                pct = count / len(df) * 100
                print(f"  {label}: {count:,} ({pct:.1f}%)")
            
            # Binary split
            is_benign = df['Label'].str.upper() == 'BENIGN'
            print(f"\nBinary Split:")
            print(f"  Normal (BENIGN): {is_benign.sum():,} ({is_benign.mean()*100:.1f}%)")
            print(f"  Attack: {(~is_benign).sum():,} ({(~is_benign).mean()*100:.1f}%)")
    
    def get_balanced_sample(self, df, samples_per_class=5000):
        """Get balanced sample from dataset"""
        if 'Label' not in df.columns:
            return df.sample(n=min(len(df), samples_per_class * 2), random_state=42)
        
        sampled_dfs = []
        for label in df['Label'].unique():
            label_df = df[df['Label'] == label]
            n_samples = min(len(label_df), samples_per_class)
            sampled_dfs.append(label_df.sample(n=n_samples, random_state=42))
        
        result = pd.concat(sampled_dfs, ignore_index=True)
        return result.sample(frac=1, random_state=42).reset_index(drop=True)
    
    def create_train_val_test_split(self, df, train_size=0.6, val_size=0.2, test_size=0.2):
        """Split data into train/validation/test sets"""
        assert abs(train_size + val_size + test_size - 1.0) < 0.01, "Sizes must sum to 1"
        
        # First split: train vs (val + test)
        train_df, temp_df = train_test_split(
            df, train_size=train_size, random_state=42, stratify=df['Label'] if 'Label' in df.columns else None
        )
        
        # Second split: val vs test
        val_ratio = val_size / (val_size + test_size)
        val_df, test_df = train_test_split(
            temp_df, train_size=val_ratio, random_state=42, 
            stratify=temp_df['Label'] if 'Label' in temp_df.columns else None
        )
        
        print(f"\n✓ Data split created:")
        print(f"  Training:   {len(train_df):,} ({len(train_df)/len(df)*100:.1f}%)")
        print(f"  Validation: {len(val_df):,} ({len(val_df)/len(df)*100:.1f}%)")
        print(f"  Test:       {len(test_df):,} ({len(test_df)/len(df)*100:.1f}%)")
        
        return train_df, val_df, test_df


class NetworkAnomalyDetector:
    """Main class for network traffic anomaly detection"""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.pca = None
        self.models = {}
        self.results = {}
        self.label_encoder = LabelEncoder()
        
    def preprocess_data(self, df, test_size=0.3):
        """Preprocess network traffic data"""
        print("\n--- Data Preprocessing ---")
        
        df = df.copy()
        
        # Standardize label column name
        if ' Label' in df.columns:
            df.rename(columns={' Label': 'Label'}, inplace=True)
        
        # Separate features and labels
        label_col = 'Label' if 'Label' in df.columns else 'label'
        
        if label_col in df.columns:
            X = df.drop([label_col], axis=1)
            # Create binary labels (BENIGN=0, Attack=1)
            y = (~(df[label_col].str.upper() == 'BENIGN')).astype(int)
        else:
            X = df
            y = None
        
        # Remove non-numeric and identifier columns
        cols_to_drop = ['difficulty', 'Flow ID', 'Source IP', 'Destination IP', 
                        'Timestamp', 'Source Port', 'Destination Port']
        for col in cols_to_drop:
            if col in X.columns:
                X = X.drop([col], axis=1)
        
        # Handle categorical features
        categorical_cols = X.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
        
        # Convert to numeric and handle any remaining issues
        X = X.apply(pd.to_numeric, errors='coerce')
        X = X.fillna(0)
        
        # Replace infinity values
        X = X.replace([np.inf, -np.inf], 0)
        
        feature_names = X.columns
        
        if test_size > 0:
            # Split data
            split_idx = int(len(X) * (1 - test_size))
            X_train, X_test = X[:split_idx], X[split_idx:]
            y_train = y[:split_idx].values if y is not None else None
            y_test = y[split_idx:].values if y is not None else None
            
            # Normalize features
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            print(f"✓ Training set: {X_train.shape[0]} samples, {X_train.shape[1]} features")
            print(f"✓ Test set: {X_test.shape[0]} samples")
            if y is not None:
                print(f"✓ Anomaly ratio - Train: {y_train.mean():.2%}, Test: {y_test.mean():.2%}")
            
            return X_train_scaled, X_test_scaled, y_train, y_test, feature_names
        else:
            # No split - just scale
            X_scaled = self.scaler.fit_transform(X)
            y_values = y.values if y is not None else None
            
            print(f"✓ Dataset: {X.shape[0]} samples, {X.shape[1]} features")
            if y is not None:
                print(f"✓ Anomaly ratio: {y_values.mean():.2%}")
            
            return X_scaled, None, y_values, None, feature_names
    
    def apply_pca(self, X_train, X_val_or_test, X_test=None, n_components=10):
        """
        Apply PCA for dimensionality reduction
        
        Supports both 2-argument and 3-argument calls:
        - apply_pca(X_train, X_test, n_components=10)
        - apply_pca(X_train, X_val, X_test, n_components=10)
        """
        # Ensure n_components doesn't exceed the number of features
        max_components = min(X_train.shape[0], X_train.shape[1])
        if n_components > max_components:
            print(f"⚠ Reducing PCA components from {n_components} to {max_components} (max available)")
            n_components = max_components
        
        self.pca = PCA(n_components=n_components, random_state=self.random_state)
        X_train_pca = self.pca.fit_transform(X_train)
        
        variance_explained = self.pca.explained_variance_ratio_.sum()
        print(f"\n✓ PCA: {n_components} components explain {variance_explained:.2%} of variance")
        
        if X_test is None:
            # Two-argument call: X_train, X_test
            X_test_pca = self.pca.transform(X_val_or_test)
            return X_train_pca, X_test_pca
        else:
            # Three-argument call: X_train, X_val, X_test
            X_val_pca = self.pca.transform(X_val_or_test)
            X_test_pca = self.pca.transform(X_test)
            return X_train_pca, X_val_pca, X_test_pca
    
    def train_isolation_forest(self, X_train, contamination=0.5):
        """Train Isolation Forest model"""
        print("\n--- Training Isolation Forest ---")
        model = IsolationForest(
            contamination=contamination,
            random_state=self.random_state,
            n_estimators=100,
            n_jobs=-1
        )
        model.fit(X_train)
        self.models['isolation_forest'] = model
        print("✓ Isolation Forest trained")
        return model
    
    def train_one_class_svm(self, X_train, nu=0.2):
        """Train One-Class SVM model"""
        print("\n--- Training One-Class SVM ---")
        # Use subset for SVM if data is large (SVM is slow)
        if len(X_train) > 10000:
            print(f"  Using subset of {10000} samples for SVM training")
            indices = np.random.choice(len(X_train), 10000, replace=False)
            X_subset = X_train[indices]
        else:
            X_subset = X_train
        
        model = OneClassSVM(nu=nu, kernel='rbf', gamma='auto')
        model.fit(X_subset)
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
        # Use subset for DBSCAN if data is large
        if len(X_train) > 10000:
            print(f"  Using subset of {10000} samples for DBSCAN")
            indices = np.random.choice(len(X_train), 10000, replace=False)
            X_subset = X_train[indices]
        else:
            X_subset = X_train
        
        model = DBSCAN(eps=eps, min_samples=min_samples)
        model.fit(X_subset)
        self.models['dbscan'] = model
        n_clusters = len(set(model.labels_)) - (1 if -1 in model.labels_ else 0)
        print(f"✓ DBSCAN trained - Found {n_clusters} clusters")
        return model
    
    def predict_anomalies(self, model_name, X_test):
        """Make predictions with specified model"""
        model = self.models[model_name]
        
        if model_name in ['isolation_forest', 'one_class_svm']:
            predictions = model.predict(X_test)
            anomaly_scores = (predictions == -1).astype(int)
        elif model_name == 'kmeans':
            distances = model.transform(X_test).min(axis=1)
            threshold = np.percentile(distances, 80)
            anomaly_scores = (distances > threshold).astype(int)
        elif model_name == 'dbscan':
            # For DBSCAN, we need to use a different approach for new data
            # Use the training labels pattern or refit
            labels = model.fit_predict(X_test)
            anomaly_scores = (labels == -1).astype(int)
        
        return anomaly_scores
    
    def evaluate_model(self, model_name, y_pred, y_true):
        """Evaluate model performance"""
        if y_true is None:
            print(f"\n⚠ No ground truth labels available for {model_name}")
            return None
        
        # Ensure arrays
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        
        accuracy = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        
        # Calculate confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
        else:
            tn, fp, fn, tp = 0, 0, 0, 0
        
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
            'tp': int(tp),
            'fp': int(fp),
            'tn': int(tn),
            'fn': int(fn)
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
        
        metrics = ['precision', 'recall', 'f1_score']
        df_results[metrics].plot(kind='bar', ax=axes[0], rot=45)
        axes[0].set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
        axes[0].set_ylabel('Score')
        axes[0].set_xlabel('Model')
        axes[0].legend(['Precision', 'Recall', 'F1-Score'])
        axes[0].set_ylim([0, 1])
        axes[0].grid(axis='y', alpha=0.3)
        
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


def main():
    """Main execution pipeline"""
    print("="*70)
    print("NETWORK TRAFFIC ANOMALY DETECTION")
    print("="*70)
    
    # Initialize
    data_manager = DatasetManager(data_dir='./data')
    detector = NetworkAnomalyDetector(random_state=42)
    
    # Load data
    preset = DatasetPresets.quick_test()
    df, stats = data_manager.load_cicids2017_multi(
        preset['files'],
        sample_per_file=preset['sample_per_file']
    )
    
    # Analyze
    data_manager.analyze_dataset(df)
    
    # Preprocess
    X_train, X_test, y_train, y_test, feature_names = detector.preprocess_data(df)
    
    # Apply PCA
    X_train_pca, X_test_pca = detector.apply_pca(X_train, X_test, n_components=10)
    
    # Visualize
    if y_test is not None:
        detector.visualize_pca(X_test_pca[:1000], y_test[:1000], "Network Traffic in PCA Space")
    
    # Train models
    detector.train_isolation_forest(X_train, contamination=0.5)
    detector.train_one_class_svm(X_train, nu=0.2)
    detector.train_kmeans(X_train, n_clusters=2)
    
    # Evaluate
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