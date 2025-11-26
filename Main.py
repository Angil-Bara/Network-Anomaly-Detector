"""
MASTER PIPELINE - Complete Network Anomaly Detection Project (WITH SUPERVISED LEARNING)
Integrates all components: data loading, preprocessing, model training,
hyperparameter tuning, evaluation, and visualization

UPDATED: Added supervised learning baselines (Random Forest, Gradient Boosting, Logistic Regression)
"""

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# Import custom modules
from Data_Loading import DatasetManager, DatasetPresets, NetworkAnomalyDetector

import time
from datetime import datetime
import os

# Optional imports with fallbacks
try:
    from Tuning import HyperparameterTuner
    TUNING_AVAILABLE = True
except ImportError:
    print("⚠️  Tuning module not found. Hyperparameter tuning disabled.")
    TUNING_AVAILABLE = False

try:
    from Autoencoder import AnomalyAutoencoder
    AUTOENCODER_AVAILABLE = True
except ImportError:
    print("⚠️  Autoencoder module not found. Autoencoder training disabled.")
    AUTOENCODER_AVAILABLE = False

try:
    from Visualization import VisualizationSuite
    VIZ_AVAILABLE = True
except ImportError:
    print("⚠️  Visualization module not found. Advanced visualizations disabled.")
    VIZ_AVAILABLE = False


class MasterPipeline:
    """Complete end-to-end pipeline for network anomaly detection"""
    
    def __init__(self, config=None):
        self.config = config or self._default_config()
        self.data_manager = DatasetManager(
            data_dir=self.config.get('data_dir', './data'),
            cache_dir=self.config.get('cache_dir', './cache')
        )
        self.detector = NetworkAnomalyDetector(random_state=self.config['random_state'])
        
        if VIZ_AVAILABLE:
            self.viz = VisualizationSuite(save_dir=self.config['output_dir'])
        else:
            self.viz = None
        
        self.data = {}
        self.models = {}
        self.results = {}
        
        os.makedirs(self.config['output_dir'], exist_ok=True)
        
        print("="*80)
        print("NETWORK ANOMALY DETECTION - MASTER PIPELINE")
        print("="*80)
        print(f"Configuration:")
        for key, value in self.config.items():
            print(f"  {key}: {value}")
        print("="*80)
    
    def _default_config(self):
        return {
            'random_state': 42,
            'data_dir': './data',
            'cache_dir': './cache',
            'output_dir': './results',
            'dataset_preset': 'quick_test',
            'train_size': 0.6,
            'val_size': 0.2,
            'test_size': 0.2,
            'run_tuning': True,
            'run_autoencoder': True,
            'n_pca_components': 10,
            'create_report': True,
            'balance_dataset': False
        }
    
    def step1_load_data(self):
        """Step 1: Load and prepare dataset"""
        print(f"\n{'='*80}")
        print("STEP 1: DATA LOADING")
        print(f"{'='*80}")
        
        start_time = time.time()
        
        try:
            preset = getattr(DatasetPresets, self.config['dataset_preset'])()
            print(f"\nUsing preset: {preset['description']}")
            
            df, stats = self.data_manager.load_cicids2017_multi(
                preset['files'],
                sample_per_file=preset['sample_per_file'],
                use_cache=True
            )
            
            if df is None or len(df) == 0:
                print("❌ Failed to load data. Exiting.")
                return False
            
            self.data_manager.analyze_dataset(df)
            
            if self.viz:
                try:
                    self.viz.plot_dataset_overview(df, save_name='01_dataset_overview.png')
                except Exception as e:
                    print(f"⚠️  Could not create dataset overview plot: {e}")
            
            if self.config.get('balance_dataset', False):
                df = self.data_manager.get_balanced_sample(df, samples_per_class=5000)
            
            train_df, val_df, test_df = self.data_manager.create_train_val_test_split(
                df,
                train_size=self.config['train_size'],
                val_size=self.config['val_size'],
                test_size=self.config['test_size']
            )
            
            self.data['raw'] = {
                'train': train_df,
                'val': val_df,
                'test': test_df,
                'full': df
            }
            
            elapsed = time.time() - start_time
            print(f"\n✅ Step 1 completed in {elapsed:.2f} seconds")
            return True
            
        except Exception as e:
            print(f"\n❌ Error in step 1: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def step2_preprocess(self):
        """Step 2: Preprocess data"""
        print(f"\n{'='*80}")
        print("STEP 2: DATA PREPROCESSING")
        print(f"{'='*80}")
        
        start_time = time.time()
        
        try:
            train_df = self.data['raw']['train']
            val_df = self.data['raw']['val']
            test_df = self.data['raw']['test']
            
            print("\nPreprocessing training set...")
            X_train_scaled, _, y_train, _, feature_names = self.detector.preprocess_data(
                train_df, test_size=0
            )
            
            print("\nPreprocessing validation set...")
            val_detector = NetworkAnomalyDetector(random_state=self.config['random_state'])
            val_detector.scaler = self.detector.scaler
            X_val_scaled, _, y_val, _, _ = self._preprocess_with_existing_scaler(val_df)
            
            print("\nPreprocessing test set...")
            X_test_scaled, _, y_test, _, _ = self._preprocess_with_existing_scaler(test_df)
            
            self.data['processed'] = {
                'X_train': X_train_scaled,
                'y_train': y_train,
                'X_val': X_val_scaled,
                'y_val': y_val,
                'X_test': X_test_scaled,
                'y_test': y_test,
                'feature_names': feature_names
            }
            
            # Apply PCA
            X_train_pca, X_val_pca, X_test_pca = self.detector.apply_pca(
                self.data['processed']['X_train'],
                self.data['processed']['X_val'],
                self.data['processed']['X_test'],
                n_components=self.config['n_pca_components']
            )
            
            self.data['pca'] = {
                'X_train': X_train_pca,
                'X_val': X_val_pca,
                'X_test': X_test_pca
            }
            
            if self.viz:
                try:
                    self.viz.plot_dimensionality_reduction(
                        self.data['processed']['X_test'][:5000],
                        self.data['processed']['y_test'][:5000],
                        method='tsne',
                        save_name='02_tsne_visualization.png'
                    )
                except Exception as e:
                    print(f"⚠️  Could not create t-SNE visualization: {e}")
            
            elapsed = time.time() - start_time
            print(f"\n✅ Step 2 completed in {elapsed:.2f} seconds")
            return True
            
        except Exception as e:
            print(f"\n❌ Error in step 2: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def _preprocess_with_existing_scaler(self, df):
        """Preprocess data using existing scaler from training"""
        df = df.copy()
        
        if ' Label' in df.columns:
            df.rename(columns={' Label': 'Label'}, inplace=True)
        
        label_col = 'Label' if 'Label' in df.columns else 'label'
        
        if label_col in df.columns:
            X = df.drop([label_col], axis=1)
            y = (~(df[label_col].str.upper() == 'BENIGN')).astype(int)
        else:
            X = df
            y = None
        
        cols_to_drop = ['difficulty', 'Flow ID', 'Source IP', 'Destination IP', 
                        'Timestamp', 'Source Port', 'Destination Port']
        for col in cols_to_drop:
            if col in X.columns:
                X = X.drop([col], axis=1)
        
        categorical_cols = X.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
        
        X = X.apply(pd.to_numeric, errors='coerce')
        X = X.fillna(0)
        X = X.replace([np.inf, -np.inf], 0)
        
        train_cols = list(self.data['processed']['feature_names']) if 'feature_names' in self.data.get('processed', {}) else None
        if train_cols:
            for col in train_cols:
                if col not in X.columns:
                    X[col] = 0
            X = X[train_cols]
        
        X_scaled = self.detector.scaler.transform(X)
        y_values = y.values if y is not None else None
        
        return X_scaled, None, y_values, None, X.columns
    
    def step3_train_baseline_models(self):
        """Step 3: Train baseline unsupervised models"""
        print(f"\n{'='*80}")
        print("STEP 3: TRAINING BASELINE MODELS (UNSUPERVISED)")
        print(f"{'='*80}")
        
        start_time = time.time()
        
        try:
            X_train = self.data['processed']['X_train']
            X_test = self.data['processed']['X_test']
            y_train = self.data['processed']['y_train']
            y_test = self.data['processed']['y_test']
            
            # Calculate optimal contamination
            contamination = min(0.5, y_train.mean())
            print(f"📊 Using contamination: {contamination:.3f}")
            
            print("\n[1/4] Training Isolation Forest...")
            self.detector.train_isolation_forest(X_train, contamination=contamination)
            y_pred_if = self.detector.predict_anomalies('isolation_forest', X_test)
            results_if = self.detector.evaluate_model('isolation_forest', y_pred_if, y_test)
            
            print("\n[2/4] Training One-Class SVM...")
            self.detector.train_one_class_svm(X_train, nu=0.2)
            y_pred_svm = self.detector.predict_anomalies('one_class_svm', X_test)
            results_svm = self.detector.evaluate_model('one_class_svm', y_pred_svm, y_test)
            
            print("\n[3/4] Training K-Means...")
            self.detector.train_kmeans(X_train, n_clusters=2)
            y_pred_kmeans = self.detector.predict_anomalies('kmeans', X_test)
            results_kmeans = self.detector.evaluate_model('kmeans', y_pred_kmeans, y_test)
            
            print("\n[4/4] Training DBSCAN...")
            self.detector.train_dbscan(X_train, eps=0.5, min_samples=5)
            y_pred_dbscan = self.detector.predict_anomalies('dbscan', X_test)
            results_dbscan = self.detector.evaluate_model('dbscan', y_pred_dbscan, y_test)
            
            self.results['baseline'] = {
                'isolation_forest': results_if,
                'one_class_svm': results_svm,
                'kmeans': results_kmeans,
                'dbscan': results_dbscan
            }
            
            if self.viz:
                try:
                    self.viz.plot_model_comparison(
                        self.results['baseline'],
                        save_name='03_baseline_comparison.png'
                    )
                except Exception as e:
                    print(f"⚠️  Could not create comparison plot: {e}")
            
            elapsed = time.time() - start_time
            print(f"\n✅ Step 3 completed in {elapsed:.2f} seconds")
            return True
            
        except Exception as e:
            print(f"\n❌ Error in step 3: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def step3b_train_supervised_models(self):
        """Step 3B: Train supervised learning baselines"""
        print(f"\n{'='*80}")
        print("STEP 3B: TRAINING SUPERVISED LEARNING BASELINES")
        print(f"{'='*80}")
        print("\nℹ️  Note: These models use labeled data (supervised learning)")
        print("   Useful when attack patterns are known and labeled")
        
        start_time = time.time()
        
        try:
            X_train = self.data['processed']['X_train']
            y_train = self.data['processed']['y_train']
            X_test = self.data['processed']['X_test']
            y_test = self.data['processed']['y_test']
            
            print(f"\nTraining on {len(X_train):,} samples")
            print(f"Testing on {len(X_test):,} samples")
            
            supervised_results = {}
            
            # ================================================================
            # Model 1: Random Forest
            # ================================================================
            print("\n" + "-"*70)
            print("[1/3] Training Random Forest Classifier...")
            print("-"*70)
            
            from sklearn.ensemble import RandomForestClassifier
            
            rf = RandomForestClassifier(
                n_estimators=100,
                max_depth=15,
                min_samples_split=10,
                min_samples_leaf=5,
                max_features='sqrt',
                class_weight='balanced',
                random_state=self.config['random_state'],
                n_jobs=-1,
                verbose=0
            )
            
            print("  Training...")
            rf.fit(X_train, y_train)
            print("  ✅ Random Forest trained")
            
            y_pred_rf = rf.predict(X_test)
            y_proba_rf = rf.predict_proba(X_test)[:, 1]
            
            rf_metrics = self._evaluate_supervised_model(
                'Random Forest', y_test, y_pred_rf, y_proba_rf
            )
            supervised_results['random_forest'] = rf_metrics
            
            # Feature importance
            feature_names = self.data['processed']['feature_names']
            importances = rf.feature_importances_
            top_features = sorted(zip(feature_names, importances), 
                                key=lambda x: x[1], reverse=True)[:10]
            
            print(f"\n  Top 10 Most Important Features:")
            for feat, imp in top_features:
                print(f"    {feat[:40]:40s} {imp:.4f}")
            
            # ================================================================
            # Model 2: Gradient Boosting
            # ================================================================
            print("\n" + "-"*70)
            print("[2/3] Training Gradient Boosting Classifier...")
            print("-"*70)
            
            from sklearn.ensemble import GradientBoostingClassifier
            
            gb = GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                min_samples_split=10,
                min_samples_leaf=5,
                subsample=0.8,
                max_features='sqrt',
                random_state=self.config['random_state'],
                verbose=0
            )
            
            print("  Training...")
            gb.fit(X_train, y_train)
            print("  ✅ Gradient Boosting trained")
            
            y_pred_gb = gb.predict(X_test)
            y_proba_gb = gb.predict_proba(X_test)[:, 1]
            
            gb_metrics = self._evaluate_supervised_model(
                'Gradient Boosting', y_test, y_pred_gb, y_proba_gb
            )
            supervised_results['gradient_boosting'] = gb_metrics
            
            # ================================================================
            # Model 3: Logistic Regression
            # ================================================================
            print("\n" + "-"*70)
            print("[3/3] Training Logistic Regression...")
            print("-"*70)
            
            from sklearn.linear_model import LogisticRegression
            
            lr = LogisticRegression(
                class_weight='balanced',
                max_iter=1000,
                solver='lbfgs',
                random_state=self.config['random_state'],
                n_jobs=-1
            )
            
            print("  Training...")
            lr.fit(X_train, y_train)
            print("  ✅ Logistic Regression trained")
            
            y_pred_lr = lr.predict(X_test)
            y_proba_lr = lr.predict_proba(X_test)[:, 1]
            
            lr_metrics = self._evaluate_supervised_model(
                'Logistic Regression', y_test, y_pred_lr, y_proba_lr
            )
            supervised_results['logistic_regression'] = lr_metrics
            
            # ================================================================
            # Store Results
            # ================================================================
            self.results['supervised'] = supervised_results
            self.models['supervised'] = {
                'random_forest': rf,
                'gradient_boosting': gb,
                'logistic_regression': lr
            }
            
            # ================================================================
            # Comparison Summary
            # ================================================================
            print(f"\n{'='*80}")
            print("SUPERVISED VS UNSUPERVISED COMPARISON")
            print(f"{'='*80}")
            
            print(f"\n{'Model':<25} {'Type':<15} {'F1-Score':<12} {'Precision':<12} {'Recall':<12}")
            print("-"*80)
            
            # Unsupervised models
            if 'baseline' in self.results:
                for model_name, metrics in self.results['baseline'].items():
                    print(f"{model_name:<25} {'Unsupervised':<15} "
                          f"{metrics['f1_score']:<12.4f} "
                          f"{metrics['precision']:<12.4f} "
                          f"{metrics['recall']:<12.4f}")
            
            # Supervised models
            for model_name, metrics in supervised_results.items():
                display_name = model_name.replace('_', ' ').title()
                print(f"{display_name:<25} {'Supervised':<15} "
                      f"{metrics['f1_score']:<12.4f} "
                      f"{metrics['precision']:<12.4f} "
                      f"{metrics['recall']:<12.4f}")
            
            elapsed = time.time() - start_time
            print(f"\n✅ Step 3B completed in {elapsed:.2f} seconds")
            return True
            
        except Exception as e:
            print(f"\n❌ Error in step 3B: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def _evaluate_supervised_model(self, model_name, y_true, y_pred, y_proba=None):
        """Helper method to evaluate supervised models"""
        from sklearn.metrics import (
            precision_score, recall_score, f1_score, 
            accuracy_score, confusion_matrix, roc_auc_score
        )
        
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        accuracy = accuracy_score(y_true, y_pred)
        
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        
        roc_auc = roc_auc_score(y_true, y_proba) if y_proba is not None else 0
        
        metrics = {
            'model': model_name,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'accuracy': accuracy,
            'fpr': fpr,
            'roc_auc': roc_auc,
            'tp': int(tp),
            'fp': int(fp),
            'tn': int(tn),
            'fn': int(fn)
        }
        
        print(f"\n  {model_name} Results:")
        print(f"  {'─'*60}")
        print(f"  Accuracy:   {accuracy:.4f}")
        print(f"  Precision:  {precision:.4f}")
        print(f"  Recall:     {recall:.4f}")
        print(f"  F1-Score:   {f1:.4f}")
        print(f"  FPR:        {fpr:.4f}")
        if y_proba is not None:
            print(f"  ROC-AUC:    {roc_auc:.4f}")
        print(f"  Confusion Matrix: TP={tp}, FP={fp}, TN={tn}, FN={fn}")
        
        return metrics
    
    def step4_hyperparameter_tuning(self):
        """Step 4: Hyperparameter tuning"""
        if not self.config['run_tuning']:
            print("\n⏭️ Skipping hyperparameter tuning (disabled in config)")
            return True
        
        if not TUNING_AVAILABLE:
            print("\n⚠️  Tuning module not available. Skipping.")
            return True
        
        print(f"\n{'='*80}")
        print("STEP 4: HYPERPARAMETER TUNING")
        print(f"{'='*80}")
        
        start_time = time.time()
        
        try:
            X_train = self.data['processed']['X_train']
            X_val = self.data['processed']['X_val']
            y_val = self.data['processed']['y_val']
            
            tuner = HyperparameterTuner(X_train, X_val, y_val)
            
            print("\n[1/3] Tuning Isolation Forest...")
            tuner.tune_isolation_forest(search_type='grid')
            
            print("\n[2/3] Tuning One-Class SVM...")
            tuner.tune_one_class_svm(search_type='random')
            
            print("\n[3/3] Tuning K-Means...")
            tuner.tune_kmeans()
            
            self.models['tuned'] = {
                'isolation_forest': tuner.get_best_model('isolation_forest'),
                'one_class_svm': tuner.get_best_model('one_class_svm'),
                'kmeans': tuner.get_best_model('kmeans')
            }
            
            try:
                tuner.plot_comparison()
            except Exception as e:
                print(f"⚠️  Could not create tuning comparison plot: {e}")
            
            tuner.save_results(f"{self.config['output_dir']}/tuning_results.json")
            
            elapsed = time.time() - start_time
            print(f"\n✅ Step 4 completed in {elapsed:.2f} seconds")
            return True
            
        except Exception as e:
            print(f"\n❌ Error in step 4: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def step5_train_autoencoder(self):
        """Step 5: Train autoencoder"""
        if not self.config['run_autoencoder']:
            print("\n⏭️ Skipping autoencoder (disabled in config)")
            return True
        
        if not AUTOENCODER_AVAILABLE:
            print("\n⚠️  Autoencoder module not available. Skipping.")
            return True
        
        print(f"\n{'='*80}")
        print("STEP 5: TRAINING AUTOENCODER")
        print(f"{'='*80}")
        
        start_time = time.time()
        
        try:
            try:
                import tensorflow as tf
            except ImportError:
                print("⚠️  TensorFlow not installed. Skipping autoencoder.")
                return True
            
            X_train = self.data['processed']['X_train']
            y_train = self.data['processed']['y_train']
            X_val = self.data['processed']['X_val']
            y_val = self.data['processed']['y_val']
            X_test = self.data['processed']['X_test']
            y_test = self.data['processed']['y_test']
            
            X_train_normal = X_train[y_train == 0]
            X_val_normal = X_val[y_val == 0]
            
            print(f"Training on {len(X_train_normal):,} normal samples")
            
            input_dim = X_train.shape[1]
            autoencoder = AnomalyAutoencoder(
                input_dim=input_dim,
                encoding_dim=32,
                architecture='deep'
            )
            
            autoencoder.fit(
                X_train_normal,
                X_val=X_val_normal,
                epochs=50,
                batch_size=256,
                patience=10,
                verbose=1
            )
            
            autoencoder.set_threshold(X_val_normal, percentile=95)
            ae_metrics = autoencoder.evaluate(X_test, y_test)
            
            try:
                autoencoder.plot_training_history()
                autoencoder.plot_reconstruction_error_distribution(
                    X_test[y_test == 0][:1000],
                    X_test[y_test == 1][:1000]
                )
            except Exception as e:
                print(f"⚠️  Could not create autoencoder visualizations: {e}")
            
            try:
                autoencoder.save_model(f"{self.config['output_dir']}/autoencoder_model.h5")
            except Exception as e:
                print(f"⚠️  Could not save autoencoder model: {e}")
            
            self.models['autoencoder'] = autoencoder
            self.results['autoencoder'] = ae_metrics
            
            elapsed = time.time() - start_time
            print(f"\n✅ Step 5 completed in {elapsed:.2f} seconds")
            return True
            
        except Exception as e:
            print(f"\n❌ Error in step 5: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def step6_final_evaluation(self):
        """Step 6: Final evaluation with supervised comparison"""
        print(f"\n{'='*80}")
        print("STEP 6: FINAL EVALUATION")
        print(f"{'='*80}")
        
        start_time = time.time()
        
        try:
            all_results = {}
            
            # Add baseline (unsupervised) results
            if 'baseline' in self.results:
                for name, metrics in self.results['baseline'].items():
                    if metrics is not None:
                        all_results[name + ' (unsup)'] = metrics
            
            # Add supervised results
            if 'supervised' in self.results:
                for name, metrics in self.results['supervised'].items():
                    if metrics is not None:
                        all_results[name + ' (sup)'] = metrics
            
            # Add autoencoder results
            if 'autoencoder' in self.results and self.results['autoencoder']:
                all_results['autoencoder (unsup)'] = self.results['autoencoder']
            
            if not all_results:
                print("⚠️  No results available for final evaluation")
                return False
            
            # Visualization
            if self.viz:
                try:
                    self.viz.plot_model_comparison(all_results, save_name='04_final_comparison.png')
                except Exception as e:
                    print(f"⚠️  Could not create final comparison plot: {e}")
                
                if self.config['create_report']:
                    try:
                        self.viz.create_report_summary(all_results, save_name='05_report_summary.png')
                    except Exception as e:
                        print(f"⚠️  Could not create report summary: {e}")
            
            # Print summary
            print(f"\n{'='*80}")
            print("FINAL RESULTS SUMMARY")
            print(f"{'='*80}")
            
            sorted_models = sorted(
                all_results.items(), 
                key=lambda x: x[1].get('f1_score', 0), 
                reverse=True
            )
            
            print(f"\n{'Rank':<6} {'Model':<35} {'Type':<12} {'F1-Score':<10} {'Precision':<10} {'Recall':<10} {'FPR':<10}")
            print("-" * 106)
            
            for rank, (name, metrics) in enumerate(sorted_models, 1):
                model_type = 'Supervised' if '(sup)' in name else 'Unsupervised'
                display_name = name.replace(' (sup)', '').replace(' (unsup)', '')
                
                print(f"{rank:<6} {display_name:<35} {model_type:<12} "
                      f"{metrics.get('f1_score', 0):<10.4f} "
                      f"{metrics.get('precision', 0):<10.4f} "
                      f"{metrics.get('recall', 0):<10.4f} "
                      f"{metrics.get('fpr', 0):<10.4f}")
            
            # Best model analysis
            best_model, best_metrics = sorted_models[0]
            best_supervised = [m for m in sorted_models if '(sup)' in m[0]][0] if any('(sup)' in m[0] for m in sorted_models) else None
            best_unsupervised = [m for m in sorted_models if '(unsup)' in m[0]][0] if any('(unsup)' in m[0] for m in sorted_models) else None
            
            print(f"\n{'='*80}")
            print("KEY FINDINGS")
            print(f"{'='*80}")
            
            print(f"\n🏆 OVERALL BEST MODEL: {best_model.replace(' (sup)', '').replace(' (unsup)', '')}")
            print(f"   F1-Score: {best_metrics.get('f1_score', 0):.4f}")
            print(f"   Type: {'Supervised' if '(sup)' in best_model else 'Unsupervised'}")
            
            if best_supervised:
                sup_name, sup_metrics = best_supervised
                print(f"\n🎯 BEST SUPERVISED: {sup_name.replace(' (sup)', '')}")
                print(f"   F1-Score: {sup_metrics.get('f1_score', 0):.4f}")
                print(f"   Precision: {sup_metrics.get('precision', 0):.4f}")
                print(f"   Recall: {sup_metrics.get('recall', 0):.4f}")
            
            if best_unsupervised:
                unsup_name, unsup_metrics = best_unsupervised
                print(f"\n🔍 BEST UNSUPERVISED: {unsup_name.replace(' (unsup)', '')}")
                print(f"   F1-Score: {unsup_metrics.get('f1_score', 0):.4f}")
                print(f"   Precision: {unsup_metrics.get('precision', 0):.4f}")
                print(f"   Recall: {unsup_metrics.get('recall', 0):.4f}")
            
            # Performance improvement
            if best_supervised and best_unsupervised:
                sup_f1 = best_supervised[1].get('f1_score', 0)
                unsup_f1 = best_unsupervised[1].get('f1_score', 0)
                improvement = ((sup_f1 - unsup_f1) / unsup_f1) * 100 if unsup_f1 > 0 else 0
                
                print(f"\n📈 SUPERVISED IMPROVEMENT: {improvement:.1f}% better F1-Score")
                print(f"   ({sup_f1:.4f} vs {unsup_f1:.4f})")
            
            self.results['summary'] = {
                'best_model': best_model,
                'best_metrics': best_metrics,
                'all_results': all_results
            }
            
            elapsed = time.time() - start_time
            print(f"\n✅ Step 6 completed in {elapsed:.2f} seconds")
            return True
            
        except Exception as e:
            print(f"\n❌ Error in step 6: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def run_complete_pipeline(self):
        """Run the complete pipeline"""
        print(f"\n{'='*80}")
        print(f"STARTING COMPLETE PIPELINE - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'='*80}")
        
        total_start = time.time()
        
        steps = [
            ('Data Loading', self.step1_load_data),
            ('Preprocessing', self.step2_preprocess),
            ('Baseline Models (Unsupervised)', self.step3_train_baseline_models),
            ('Supervised Baselines', self.step3b_train_supervised_models),
            ('Hyperparameter Tuning', self.step4_hyperparameter_tuning),
            ('Autoencoder Training', self.step5_train_autoencoder),
            ('Final Evaluation', self.step6_final_evaluation)
        ]
        
        for i, (name, step) in enumerate(steps, 1):
            print(f"\n{'='*80}")
            print(f"EXECUTING STEP {i}/{len(steps)}: {name.upper()}")
            print(f"{'='*80}")
            
            success = step()
            if not success:
                print(f"\n❌ Pipeline failed at step {i}: {name}")
                return False
        
        total_elapsed = time.time() - total_start
        
        print(f"\n{'='*80}")
        print("🎉 PIPELINE COMPLETED SUCCESSFULLY!")
        print(f"{'='*80}")
        print(f"Total execution time: {total_elapsed:.2f} seconds ({total_elapsed/60:.2f} minutes)")
        print(f"Results saved to: {self.config['output_dir']}")
        
        return True


def main():
    """Main execution function"""
    config = {
        'random_state': 42,
        'data_dir': './data',
        'cache_dir': './cache',
        'output_dir': './results',
        'dataset_preset': 'single_day',     # Use more data
        'train_size': 0.6,
        'val_size': 0.2,
        'test_size': 0.2,
        'run_tuning': True,                 # Enable tuning
        'run_autoencoder': True,
        'balance_dataset': True,            # Balance dataset
        'n_pca_components': 20,             # More components
        'create_report': True
    }
    
    print("\n" + "="*80)
    print("NETWORK ANOMALY DETECTION - MASTER PIPELINE")
    print("CSCI 4380: Data Mining Project")
    print("="*80)
    print("\nNOTE: Place CICIDS2017 CSV files in ./data/ directory")
    print("Download from: https://www.kaggle.com/datasets/dhoogla/cicids2017")
    print("="*80)
    
    pipeline = MasterPipeline(config)
    success = pipeline.run_complete_pipeline()
    
    if success:
        print("\n✅ All done! Check the './results' folder for outputs.")
    else:
        print("\n⚠️ Pipeline did not complete successfully.")
    
    return pipeline


if __name__ == "__main__":
    pipeline = main()