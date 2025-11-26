# 🛡️ Network Traffic Anomaly Detection

A comprehensive machine learning framework for detecting network intrusions and anomalies using the CICIDS2017 dataset. This project implements and compares multiple supervised and unsupervised learning algorithms, including deep learning autoencoders.

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://www.tensorflow.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0%2B-green.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## 📋 Table of Contents
- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Dataset](#dataset)
- [Algorithms Implemented](#algorithms-implemented)
- [Usage Examples](#usage-examples)
- [Results Visualization](#results-visualization)
- [Configuration](#configuration)
- [Contributing](#contributing)
- [Citation](#citation)
- [License](#license)

## ✨ Features

### 🎯 Multiple Detection Methods
- **Unsupervised Learning**: Isolation Forest, One-Class SVM, K-Means, DBSCAN
- **Supervised Learning**: Random Forest, Gradient Boosting, Logistic Regression
- **Deep Learning**: Variational Autoencoders (VAE), Deep Autoencoders, Sparse Autoencoders

### 🔧 Advanced Capabilities
- ⚡ Automated hyperparameter tuning (Grid Search & Random Search)
- 📊 Comprehensive visualization suite with 15+ plot types
- 🎨 t-SNE and PCA dimensionality reduction
- 📈 ROC curves, Precision-Recall curves, and confusion matrices
- 💾 Model persistence and result caching
- 🔄 Modular pipeline architecture
- 📄 Automatic report generation

### 📊 Performance Metrics
- Precision, Recall, F1-Score
- False Positive Rate (FPR)
- ROC-AUC scores
- Confusion matrices
- Training time comparisons

## 📁 Project Structure

```
network-anomaly-detection/
│
├── Main.py                    # Master pipeline orchestrator
├── Data_Loading.py            # Dataset management and preprocessing
├── Autoencoder.py            # Deep learning autoencoder models
├── Tuning.py                 # Hyperparameter optimization
├── Visualization.py          # Advanced plotting and reporting
├── Network_Anomaly.py        # Standalone starter implementation
│
├── data/                     # Place CICIDS2017 CSV files here
│   └── [CSV files]
│
├── results/                  # Output directory for models and plots
│   ├── figures/
│   ├── models/
│   └── tuning_results.json
│
├── cache/                    # Cached preprocessed data
│
├── requirements.txt          # Python dependencies
└── README.md                # This file
```

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager
- 8GB+ RAM recommended
- GPU optional (for faster autoencoder training)

### Setup

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/network-anomaly-detection.git
cd network-anomaly-detection
```

2. **Create virtual environment** (recommended)
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

### Dependencies
```txt
numpy>=1.21.0
pandas>=1.3.0
matplotlib>=3.4.0
seaborn>=0.11.0
scikit-learn>=1.0.0
tensorflow>=2.8.0  # For autoencoder models
tqdm>=4.62.0
```

## 📊 Dataset

This project uses the **CICIDS2017** dataset, a modern network intrusion detection dataset.

### Download Dataset
1. **Option 1**: [Kaggle](https://www.kaggle.com/datasets/dhoogla/cicids2017)
2. **Option 2**: [Official UNB Site](https://www.unb.ca/cic/datasets/ids-2017.html)

### Setup Dataset
```bash
mkdir data
# Place downloaded CSV files in the data/ directory
```

### Dataset Statistics
- **Total Records**: ~2.8 million network flows
- **Features**: 78 network traffic features
- **Attack Types**: DoS, DDoS, Port Scan, Infiltration, Web Attacks, Botnet, Brute Force
- **Normal Traffic**: BENIGN class
- **File Format**: CSV with header row

### Preset Configurations
The project includes convenient dataset presets:
- `quick_test`: 5K samples per file (fast testing)
- `single_day`: 20K samples per file (moderate)
- `multi_attack`: 25K samples, multiple attack types
- `full_dataset`: Complete dataset (all records)

## 🤖 Algorithms Implemented

### Unsupervised Learning
| Algorithm | Description | Best For |
|-----------|-------------|----------|
| **Isolation Forest** | Ensemble tree-based anomaly detection | High-dimensional data, fast training |
| **One-Class SVM** | Support vector machine for novelty detection | Small to medium datasets |
| **K-Means Clustering** | Distance-based clustering | Identifying attack clusters |
| **DBSCAN** | Density-based clustering | Discovering unknown patterns |

### Supervised Learning
| Algorithm | Description | Best For |
|-----------|-------------|----------|
| **Random Forest** | Ensemble decision trees | High accuracy, interpretable |
| **Gradient Boosting** | Sequential ensemble learning | Best overall performance |
| **Logistic Regression** | Linear classification baseline | Fast inference, interpretable |

### Deep Learning
| Architecture | Description | Best For |
|--------------|-------------|----------|
| **Deep Autoencoder** | 5-7 layer neural network | Complex pattern learning |
| **Sparse Autoencoder** | L1-regularized encoder | Feature learning |
| **Variational Autoencoder (VAE)** | Probabilistic autoencoder | Generative modeling |

## 💻 Quick Start

### Basic Usage

```python
from Main import MasterPipeline

# Initialize pipeline with default config
pipeline = MasterPipeline()

# Run complete analysis
pipeline.run_complete_pipeline()
```

### Custom Configuration

```python
config = {
    'dataset_preset': 'single_day',     # Dataset size
    'run_tuning': True,                 # Enable hyperparameter tuning
    'run_autoencoder': True,            # Train deep learning models
    'balance_dataset': True,            # Balance classes
    'n_pca_components': 20,             # PCA dimensions
    'output_dir': './results'           # Output directory
}

pipeline = MasterPipeline(config)
pipeline.run_complete_pipeline()
```

### Step-by-Step Execution

```python
from Main import MasterPipeline

pipeline = MasterPipeline()

# Execute individual steps
pipeline.step1_load_data()                    # Load CICIDS2017 data
pipeline.step2_preprocess()                   # Clean and normalize
pipeline.step3_train_baseline_models()        # Unsupervised models
pipeline.step3b_train_supervised_models()     # Supervised models
pipeline.step4_hyperparameter_tuning()        # Optimize parameters
pipeline.step5_train_autoencoder()            # Deep learning
pipeline.step6_final_evaluation()             # Compare all models
```

## 📖 Usage Examples

### Example 1: Quick Test with Visualization

```python
from Data_Loading import DatasetManager, DatasetPresets
from Visualization import VisualizationSuite

# Load small sample
manager = DatasetManager()
preset = DatasetPresets.quick_test()
df, stats = manager.load_cicids2017_multi(
    preset['files'],
    sample_per_file=preset['sample_per_file']
)

# Visualize dataset
viz = VisualizationSuite()
viz.plot_dataset_overview(df)
```

### Example 2: Train Specific Model

```python
from Data_Loading import NetworkAnomalyDetector

# Initialize
detector = NetworkAnomalyDetector()

# Preprocess
X_train, X_test, y_train, y_test, features = detector.preprocess_data(df)

# Train Isolation Forest
detector.train_isolation_forest(X_train, contamination=0.2)

# Evaluate
y_pred = detector.predict_anomalies('isolation_forest', X_test)
results = detector.evaluate_model('isolation_forest', y_pred, y_test)
```

### Example 3: Autoencoder Training

```python
from Autoencoder import AnomalyAutoencoder

# Create deep autoencoder
autoencoder = AnomalyAutoencoder(
    input_dim=77,
    encoding_dim=32,
    architecture='deep'  # Options: 'shallow', 'deep', 'sparse', 'variational'
)

# Train on normal traffic only
X_normal = X_train[y_train == 0]
autoencoder.fit(X_normal, epochs=50, batch_size=256)

# Set threshold and detect anomalies
autoencoder.set_threshold(X_val_normal, percentile=95)
predictions, errors = autoencoder.predict(X_test)
```

### Example 4: Hyperparameter Tuning

```python
from Tuning import HyperparameterTuner

# Initialize tuner
tuner = HyperparameterTuner(X_train, X_val, y_val)

# Tune Isolation Forest
if_results = tuner.tune_isolation_forest(search_type='grid')

# Get best model
best_model = tuner.get_best_model('isolation_forest')

# Visualize results
tuner.plot_comparison()
tuner.save_results('tuning_results.json')
```

## 📊 Results Visualization

The project includes comprehensive visualization capabilities:

### Dataset Analysis
- Label distribution bar charts
- Feature variance analysis
- Class balance pie charts
- Statistical summary tables

### Model Performance
- Multi-model comparison bar charts
- ROC curves with AUC scores
- Precision-Recall curves
- Confusion matrices (normalized & absolute)
- Radar charts for overall comparison

### Dimensionality Reduction
- t-SNE 2D/3D visualizations
- PCA scatter plots with variance explained
- Interactive cluster visualizations

### Example Output
```python
from Visualization import VisualizationSuite

viz = VisualizationSuite(save_dir='./results/figures')

# Compare all models
viz.plot_model_comparison(results_dict)

# Create comprehensive report
viz.create_report_summary(results_dict)

# Visualize data in 2D
viz.plot_dimensionality_reduction(X_test, y_test, method='tsne')
```

## ⚙️ Configuration

### Dataset Presets
```python
# Quick testing (5,000 samples per file)
config['dataset_preset'] = 'quick_test'

# Single day analysis (20,000 samples)
config['dataset_preset'] = 'single_day'

# Multiple attack types (25,000 samples)
config['dataset_preset'] = 'multi_attack'

# Full dataset (all records)
config['dataset_preset'] = 'full_dataset'
```

### Train/Validation/Test Split
```python
config['train_size'] = 0.6   # 60% training
config['val_size'] = 0.2     # 20% validation
config['test_size'] = 0.2    # 20% testing
```

### Feature Engineering
```python
config['n_pca_components'] = 20        # PCA dimensions
config['balance_dataset'] = True       # Balance classes
```

### Model Training
```python
config['run_tuning'] = True            # Hyperparameter optimization
config['run_autoencoder'] = True       # Train deep learning models
config['create_report'] = True         # Generate summary report
```

## 📈 Actual Results (CICIDS2017 DDoS Dataset)

### Performance Metrics (Test Set: 2,000 samples)

| Rank | Model | Type | F1-Score | Precision | Recall | FPR |
|------|-------|------|----------|-----------|--------|-----|
| 🥇 1 | **Random Forest** | Supervised | **1.0000** | 1.0000 | 1.0000 | 0.0000 |
| 🥈 2 | **Gradient Boosting** | Supervised | **1.0000** | 1.0000 | 1.0000 | 0.0000 |
| 🥉 3 | **Logistic Regression** | Supervised | **0.9965** | 0.9930 | 1.0000 | 0.0070 |
| 4 | Isolation Forest | Unsupervised | 0.4177 | 0.4154 | 0.4200 | 0.5910 |
| 5 | Deep Autoencoder | Unsupervised | 0.3312 | 0.7977 | 0.2090 | 0.0530 |
| 6 | DBSCAN | Unsupervised | 0.2240 | 0.2912 | 0.1820 | 0.4430 |
| 7 | One-Class SVM | Unsupervised | 0.1375 | 0.2424 | 0.0960 | 0.3000 |
| 8 | K-Means | Unsupervised | 0.1271 | 0.2225 | 0.0890 | 0.3110 |

### Key Findings
- 🏆 **Perfect Detection**: Random Forest & Gradient Boosting achieved 100% F1-Score (0 errors on 2,000 test samples)
- 📊 **Supervised Advantage**: 139.4% improvement over best unsupervised method
- 🎯 **Low False Positives**: Autoencoder achieved 79.8% precision with only 5.3% FPR
- ⚡ **Real-Time Capable**: Isolation Forest trained in <2 seconds with 42% F1-Score
- 🔍 **Feature Importance**: Forward packet length and timing are strongest attack indicators

**Full analysis available in [RESULTS_SUMMARY.md](RESULTS_SUMMARY.md)**

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

### Development Setup
```bash
# Fork the repository
git checkout -b feature/your-feature-name

# Make changes and test
python Main.py

# Submit pull request
```

### Areas for Contribution
- Additional anomaly detection algorithms
- Real-time streaming detection
- Additional datasets (NSL-KDD, UNSW-NB15)
- Model deployment utilities
- Performance optimizations

## 📚 Citation

If you use this project in your research, please cite:

```bibtex
@software{network_anomaly_detection,
  author = {Your Name},
  title = {Network Traffic Anomaly Detection Framework},
  year = {2024},
  publisher = {GitHub},
  url = {https://github.com/yourusername/network-anomaly-detection}
}
```

### Dataset Citation
```bibtex
@inproceedings{sharafaldin2018toward,
  title={Toward generating a new intrusion detection dataset and intrusion traffic characterization},
  author={Sharafaldin, Iman and Lashkari, Arash Habibi and Ghorbani, Ali A},
  booktitle={ICISSp},
  pages={108--116},
  year={2018}
}
```

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- CICIDS2017 dataset by Canadian Institute for Cybersecurity (CIC)
- scikit-learn community for ML algorithms
- TensorFlow team for deep learning framework
- All contributors and researchers in network security

## 📧 Contact

- **Project Link**: https://github.com/yourusername/network-anomaly-detection
- **Issues**: https://github.com/yourusername/network-anomaly-detection/issues
