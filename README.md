# Graph Neural Network (GCN) on Cora Dataset

This project implements a 2-layer Graph Convolutional Network (GCN) using PyTorch Geometric for node classification on the Cora citation network dataset.

## Project Overview

The Cora dataset consists of scientific research papers connected through citation links.

- Nodes → Research papers  
- Edges → Citations  
- Task → Classify each paper into one of 7 categories  

## Model Architecture

- GCN Layer 1 → 16 hidden units
- ReLU activation
- GCN Layer 2 → Output layer
- Log Softmax output
- Optimizer → Adam
- Loss → Negative Log Likelihood

## Results

Test Accuracy Achieved: **77.30%**

## Technologies Used

- Python
- PyTorch
- PyTorch Geometric

## How to Run

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python3 gnn_cora.py