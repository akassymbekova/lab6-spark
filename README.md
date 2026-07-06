# Bank Customer Churn Prediction with Apache Spark

[![Python Version](https://img.shields.io/badge/python-3.8+-blue.svg)](https://python.org)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Spark Version](https://img.shields.io/badge/spark-3.5.0-orange.svg)](https://spark.apache.org)

A production-grade machine learning pipeline using Apache Spark ML on Amazon EMR to predict customer churn in a distributed computing environment.

---

## 📋 Overview

This project implements a complete end-to-end ML pipeline for predicting customer churn using Apache Spark MLlib on Amazon EMR. The pipeline demonstrates enterprise-level distributed data processing, feature engineering, model training, and evaluation.

## 📊 Dataset

**Bank Customer Churn Dataset**  
**Source:** [Kaggle - Churn Modelling Dataset](https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling)

### Target Variable
- `Exited` — Binary indicator (0 = Customer retained, 1 = Customer churned)

### Feature Set
**Numerical Features:**
- `CreditScore` — Customer credit score
- `Age` — Customer age in years
- `Tenure` — Number of years as a customer
- `Balance` — Account balance
- `NumOfProducts` — Number of bank products used
- `EstimatedSalary` — Annual estimated salary

**Categorical Features:**
- `Geography` — Customer location (France, Germany, Spain)
- `Gender` — Customer gender (Male, Female)

**Data Storage:** Dataset uploaded to HDFS and processed using Spark's distributed file reading capabilities.

---

## ☁️ EMR Cluster Configuration

**Platform:** Amazon EMR (AWS Academy Learner Lab)

| Component | Specification |
|-----------|--------------|
| EMR Version | emr-7.12.0 |
| Applications | Hadoop 3.4.0, Spark 3.5.0 |
| Master Node | 1 × m4.large |
| Core Nodes | 2 × m4.large |
| Resource Manager | Apache YARN |
| Cluster Mode | Production (Multi-node) |

---

## 🔧 Spark ML Pipeline Architecture

The pipeline implements the standard Spark ML `Pipeline` API with the following stages:

```
Data Ingestion (HDFS)
    ↓
Categorical Encoding (StringIndexer → OneHotEncoder)
    ↓
Feature Assembly (VectorAssembler)
    ↓
Feature Normalization (StandardScaler)
    ↓
Model Training (Logistic Regression)
    ↓
Prediction & Evaluation
```

### Pipeline Components

1. **Data Loading** — Distributed CSV reading from HDFS
2. **String Indexing** — Convert categorical variables to numeric indices
3. **One-Hot Encoding** — Transform indexed categories into binary vectors
4. **Vector Assembly** — Combine all features into a single feature vector
5. **Feature Scaling** — Standardize features using mean/variance normalization
6. **Model Training** — Train Logistic Regression classifier
7. **Prediction** — Generate predictions on test set
8. **Evaluation** — Calculate accuracy and performance metrics

---

## 📁 Project Structure

customer-churn-prediction-spark/
├── churn_pipeline.py # Full pipeline (categorical + numerical)
├── churn_pipeline_no_cat.py # Ablation study (numerical only)
├── README.md # Project documentation
├── requirements.txt 
├── .gitignore
└── data/ 
└── Churn_Modelling.csv 

---

## 🚀 Execution Instructions

### Baseline Model (Full Feature Set)
Trains the model using both categorical and numerical features:

```bash
spark-submit \
  --master yarn \
  --deploy-mode client \
  churn_pipeline.py
```

### Feature Ablation Experiment (Numerical Only)
Evaluates model performance without categorical features:

```bash
spark-submit \
  --master yarn \
  --deploy-mode client \
  churn_pipeline_no_cat.py
```

---

## 📈 Experimental Results

### Feature Ablation Analysis

To quantify the contribution of categorical features, an ablation study was conducted by removing `Geography` and `Gender` from the feature set.

| Configuration | Features Used | Accuracy |
|--------------|---------------|----------|
| **Baseline** | Numerical + Categorical | **~0.79** |
| **Ablation** | Numerical Only | ~0.78 |

**Key Findings:**
- Categorical features contribute **measurable predictive value**
- Removing `Geography` and `Gender` resulted in a **~1% accuracy decrease**
- Geographic location and gender provide discriminative information for churn prediction
- The model benefits from demographic and location-based features

---

### File Descriptions

- **`churn_pipeline.py`** — Complete Spark ML pipeline with all features (categorical + numerical)
- **`churn_pipeline_no_cat.py`** — Feature ablation variant using only numerical features
- **`README.md`** — Comprehensive project documentation and execution guide

---

## ⚙️ Technical Implementation Details

### Design Principles
- **Distributed Processing:** All operations performed on EMR cluster using Spark
- **No Local Dependencies:** Zero usage of scikit-learn or single-machine ML libraries
- **Dynamic File Paths:** HDFS paths used; no hardcoded local file references
- **YARN Resource Management:** Cluster resources managed by YARN scheduler
- **Client Deploy Mode:** Interactive debugging and log visibility

### Spark Configuration
- **Master:** YARN cluster resource manager
- **Deploy Mode:** Client (driver runs on submission node)
- **Execution Engine:** Spark SQL + MLlib
- **Data Format:** CSV with header inference

---

## 🎯 Learning Outcomes

This lab successfully demonstrates:

1. ✅ Distributed machine learning pipeline development
2. ✅ Amazon EMR cluster provisioning and management
3. ✅ Spark ML API usage (Pipeline, Transformers, Estimators)
4. ✅ Feature engineering in distributed environments
5. ✅ Experimental methodology (ablation studies)
6. ✅ HDFS data storage and access patterns
7. ✅ YARN resource management integration

---

## 📝 Notes

- All data processing performed in **distributed mode** on Amazon EMR
- Pipeline follows **Spark ML best practices** for production deployments
- Code is **cloud-agnostic** and transferable to other Spark environments
- Results are **reproducible** given the same EMR configuration

## 📝 Author

GitHub: @akassymbekova
Project Link: customer-churn-prediction-spark

