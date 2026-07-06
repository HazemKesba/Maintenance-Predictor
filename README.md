# Maintenance Predictor

A full ML pipeline that creates new features, trains models, fine-tunes, and ranks them based on their precision at a target recall to find the most cost-efficient model.

# The Business Problem

Unplanned machine failures can cost factories thousands of dollars in downtime and lost production. However, hiring engineers to continuously monitor every machine is impractical and expensive. Therefore, the core objective of this pipeline is minimizing the missed failures (False Negatives) while maintaining decent precision to reduce the amount of expensive false alarms (False Positives).

# The Architecture

### The pipeline consists of 4 main components:

Data Loader &rarr; Features Pipeline &rarr; Training &rarr; Evaluation

### Data Loader:

- Loads raw data from `dataset/` directory.
- Creates the train/test split with label stratification.

### Features Pipeline:

- Calculates new features.
- Performs standardization on numerical columns.
- Transforms categorical columns via ordinal encoding.
- Creates a `Pipeline` object with these steps.

### Training:

- Reads models and their corresponding hyperparameter spaces from `src/config.py`.
- Performs hyperparameter optimization using `GridSearchCV` with **Average Precision** as the scoring method.
- Saves transformed data, preprocessing pipeline and fine-tuned models to the `artifacts/` directory.
- Outputs training results to the terminal.

### Evaluation:

- Iterates through models in `artifacts/models`.
- Optimizes their thresholds for a target recall.
- Ranks models based on precision.
- Outputs ranked models with their recall, precision and operational thresholds.

# Data & Features

The dataset used in this project is [Machine Predictive Maintenance Classification on Kaggle.](https://www.kaggle.com/datasets/shivamb/machine-predictive-maintenance-classification)

### Raw Sensor Data

The original dataset consists of 10,000 instances with the following columns:

- **Metadata:** `UDI` (Machine Index), `Product ID`, `Type` (Product Quality Variant).
- **Sensor Metrics:** `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`.
- **Target Variables:** `Target` (Binary Failure Label).
  _Note: The `Failure Type` column was dropped as this project focuses on binary classification (failure vs. non-failure) to optimize the overall recall threshold._

### Feature Engineering

To help the models capture the complex relations between the sensor data and the machines's physical state, four new features were engineered from the raw sensor data:

- **Power Output:** `Rotational speed [rpm] * Torque [Nm]`
  _(Captures the overall mechanical work and strain on the engine)._
- **Heat Delta:** `Process temperature [K] - Air temperature [K]`
  _(Measures the heat dissipation efficiency; a widening gap indicates cooling failure)._
- **Overstrain:** `Tool wear [min] * Torque [Nm]`
  _(Calculates the cumulative physical stress applied to the machine's tools)._
- **Chatter Metric:** `Rotational speed [rpm] / Torque [Nm]`
  _(Identifies abnormal ratios that often precede mechanical breakdown)._

# The Results

The results can be summarized into the following points:

- **Ensembles Win:** The strongest model is `StackingClassifier` hitting the **91.18% target recall** at a highly stable threshold (0.22), while `RandomForestClassifier` proved to be better globally _(at the default threshold)_ .

- **Best Scoring Method:** By fine-tuning the models using `Average Precision`, the precision peaked at 35.23% for the required recall.

- **Unsupervised Learning Dilemma:** `IsolationForest` was in last place (at 5.67% precision). Because the sensor data formed a cohesive cloud, the anomalies (broken machines) were buried within sub-clusters of healthy machines. To meet the target recall, the algorithm had to classify these healthy sub-clusters as failures, causing an explosion in False Positives.

_Note: For the deep-dive technical breakdowns and t-SNE visualizations, please see [`notebooks/03_conclusion.ipynb`](notebooks/03_conclusion.ipynb)._

# Quickstart

### Prerequisites

Ensure you have Python 3.8+ installed on your system.

### Installation

1. **Clone the repository:**

```bash
git clone https://github.com/HazemKesba/Maintenance-Predictor.git
cd Maintenance-Predictor
```

2. **Create and activate a virtual environment:**

```bash
# On macOS/Linux
python -m venv .venv
source venv/bin/activate

# On Windows
python -m venv .venv
venv\Scripts\activate
```

3. **Install the required dependencies:**

```bash
pip install -r requirements.txt
```

### Running the Pipeline

To execute the automated end-to-end pipeline:

```bash
python src/evaluate.py
```

(Note: Ensure the Kaggle dataset is downloaded, extracted and placed in the `dataset/` directory as `predictive_maintenance.csv` before running).

### Exploring the Results

To view the t-SNE visualizations and the final model showdown, launch Jupyter to view the conclusion notebook:

```bash
jupyter notebook notebooks/03_conclusion.ipynb
```
