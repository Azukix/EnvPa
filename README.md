# EnvPa: Multi-Task Graph Neural Network for Molecular Partition Parameter Prediction

**EnvPa** is a multi-task relational graph neural network framework designed to predict **9 environmental partition parameters** (`KOW`, `PL`, `SW`, `HL`, `KOA`, `KOC`, `BAF`, `BCF`, `BMF`), with integrated **Applicability Domain (AD)** evaluation and **model interpretability** (Attention & Shapley heatmaps).

The software, data with .csv and model with .pth can be download in Zenodo
***

## Repository Structure

```text

├── analyze_shared_features.py     # Shared feature analysis across tasks
├── build_graph_dataset.py         # Build DGL molecular graph datasets for model training & evaluation
├── build_graph_dataset-app.py     # Build DGL molecular graph datasets for chemical inventory screening
├── FragmentDescriptors.csv        # RDKit SMARTS functional group fragment descriptors
├── MT.py                          # Multi-task GNN model training script
├── preMT.py                       # Predicate script for modeling splits (train/val/test)
├── preMT-app.py                   # Predicate script for chemical inventory screening
├── SHAP-bee.py                    # Generate SHAP beeswarm summary plots
├── viz.py                         # Generate Attention & Shapley visualization heatmaps
├── Vis_Result.zip                 # Archived visualization outputs
│
├── AD/                            # Applicability Domain (AD) evaluation module
│   ├── metAppDomain_ADM.py        # Core AD metrics & NSG algorithm
│   ├── pyAppDomain.py             # AD helper utilities
│   ├── start-ad.py                # AD evaluation entry script
│   └── Ultimate_GridScan_Top.csv  # Pre-optimized AD threshold parameters
│
├── application/                   # Screening outputs for chemical inventory
│   ├── MT_test_predict.csv        # Outputs for inventory chemicals
│   └── Ultimate_GridScan_Top1.csv # Pre-optimized AD threshold parameters
│
├── data/                          # Input datasets
│   ├── partation0325.csv          # One fold of cross-validation dataset used for modeling
│   └── application.csv            # External chemical inventory list
│
├── model/                         # Trained model checkpoints
│   └── MT_early_stop.pth          # Pre-trained multi-task GNN weights (early stopping)
│
├── predicted/                     # Outputs for modeling splits
│   ├── MT_train_predict.csv       # Training set outputs
│   ├── MT_val_predict.csv         # Validation set outputs
│   └── MT_test_predict.csv        # Test set outputs
│
├── result/                        # Overall evaluation metrics
│   └── MT_result.csv              # Model performance summary across 9 tasks
│
└── utils/                         # Core utility modules
    ├── __init__.py
    ├── build_dataset.py           # Dataset construction and graph loading utilities
    ├── MY_GNN.py                  # MGA architecture, evaluation & visualization functions
    ├── shaply_dgl.py              # Shapley value computation for DGL graphs
    └── weight_visualization2.py   # Atom/bond attention weight rendering utilities
```

## Workflow

### 1. Modeling & Evaluation

1. Build Graphs: Run build\_graph\_dataset.py using data/partation0325.csv (one fold of cross-validation).

2. Train Model: Run MT.py to train the multi-task GNN. Best weights are saved to model/MT\_early\_stop.pth.

3. Predicate: Run preMT.py to generate outputs for train/val/test splits in predicted/.

4. Evaluate AD: Run AD/start-ad.py using AD/Ultimate\_GridScan\_Top1-1112.csv.

5. Interpretability: Run viz.py (Attention & Shapley heatmaps), SHAP-bee.py (SHAP beeswarm plots), or analyze\_shared\_features.py.

### 2. Chemical Inventory Application

1. Build Graphs: Run build\_graph\_dataset-app.py on data/application.csv.

2. Predicate: Run preMT-app.py using model/MT\_early\_stop.pth. Outputs are saved to application/MT\_test\_predict.csv.

## Data Note

* data/partation0325.csv: One fold from the cross-validation split used during model development.

* data/application.csv: External chemical inventory list for downstream screening.

## Requirements

* Python 3.10+

* PyTorch

* DGL (Deep Graph Library)

* RDKit

* pandas, numpy, matplotlib, scikit-learn
