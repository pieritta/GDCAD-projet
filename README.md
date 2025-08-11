# GDCAD

The official implementation of the **GDCAD** model from our study *Graph Deviation Clustering Anomaly Detection in Water Distribution Networks*.  
The official GDCAD code implementation of our paper, *Using Machine Learning for Early Anomaly Detection in a Water Distribution Network*.

---

## Model Description

The complete architecture of our approach, **GDCAD (Graph Deviation Clustering Anomaly Detection)**, is described below.

GDCAD is a hybrid anomaly detection framework designed for **water distribution networks**, combining **statistical clustering**, **graph representation learning**, and **graph attention mechanisms** to detect anomalies in real time such as leaks, sensor faults, or pressure drops.

The model leverages both **temporal patterns at the node level** and **spatial dependencies at the graph level** to improve detection accuracy and robustness.

---
### Step 1 — GMM-based Pre-clustering

We apply a **Gaussian Mixture Model (GMM)** to the multivariate time-series data collected by the network sensors. This step clusters similar operational patterns and isolates abnormal distributions before graph construction.  



### Step 2 — Feature Extraction via Node Embeddings

Within each cluster, we generate **node embeddings** that capture both historical temporal features and physical attributes of the network nodes.  



### Step 3 — Dynamic Graph Structuring

The water network is modeled as a **dynamic graph** where nodes represent sensors, and edges capture both the **physical connectivity** and the **statistical correlations** between sensor measurements over time.  



### Step 4 — Graph Attention-based Deviation Detection

We use a **graph attention mechanism** inspired by the **Graph Deviation Network (GDN)** to learn spatio-temporal dependencies among connected nodes and detect deviations from normal patterns.  


### Step 5 — Final Anomaly Prediction

A fully connected layer outputs an **anomaly score** for each node at each timestamp. Scores exceeding a defined threshold indicate an anomaly, which can then be analyzed or addressed.

---

## Architecture

Here is the architecture of our model:

<img src="images/GRAPHfinalGDCAD.png" alt="GDCAD Model Architecture" width="450"/>

---


## Setup

First, clone this repository and navigate to the project folder:  
https://github.com/pieritta/GDCAD-projet.git  
To run this code properly, you must update your Google Colab environment.

---


## Dataset

- `examples/herbert_train.csv`: training dataset containing sensor measurements from the water distribution network  
- `examples/herbert_test.csv`: testing dataset used for model evaluation  


## Project Structure


```bash
gdcad/
│
├── gdcad/ # Main source code
│ ├── init.py
│ ├── generate.py # Data, graph or embedding generation
│ ├── graphanomaly.py # Implementation of the GDCAD model (Graph Deviation Anomaly Detection)
│ ├── plot.py # Visualization functions for results
│
├── examples/ # Sample datasets for training and testing
│ ├── herbert_train.csv
│ ├── herbert_test.csv
│
├── images/ # Images used for README or result illustrations
│ ├── GRAPHfinalGDCAD.png # Diagram illustrating the model architecture
│
├── preprocessing.py # Data preprocessing script (e.g. clustering, GMM)
├── example_gdcad_herbert.ipynb # Example notebook demonstrating model use on a real dataset
├── tests/ # Unit tests
│ └── test_refactor.py
│
├── .git/ # Git version control folder (not included in final repo)
│
└── README.md # (This file)
```

## Citation


