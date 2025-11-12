# ESADE Guest Lecture: Taktile Decision API

This repository contains materials for the ESADE guest lecture on using the Taktile Decision API for credit risk decisioning.

## Overview

This project demonstrates how to interact with the Taktile Decision API to make credit risk decisions. The API uses a pre-trained machine learning model that predicts the probability of credit delinquency based on customer features.

The model is trained on the ["Give Me Some Credit" dataset from Kaggle](https://www.kaggle.com/c/GiveMeSomeCredit), which contains historical credit data. The model uses three key features:
- `age`
- `monthly_income`
- `days_past_due_30_59` (number of times 30-59 days past due)

## Setup

### Prerequisites

- Python 3.10 (required, see `pyproject.toml` for version constraints)
- `uv` package manager (recommended) or `pip`
- API key (provided during the lecture)

### Installing Dependencies

#### Option 1: Using `uv` (Recommended)

If you don't have `uv` installed, install it first:

```bash
# On macOS/Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Or using pip
pip install uv
```

Then install project dependencies:

```bash
uv sync
```

This will create a virtual environment and install all dependencies including:
- `numpy`, `pandas`, `scikit-learn`
- `skl2onnx`, `onnx`
- `python-dotenv`, `requests` (for API calls)
- `ipykernel` (for Jupyter notebooks)

#### Option 2: Using `pip`

If you prefer using `pip`, create a virtual environment first:

```bash
python3.10 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

Then install dependencies:

```bash
pip install -r requirements.txt
```

### Setting Up API Credentials

Create a `.env` file in the project root with your Taktile API key:

```bash
TKTL_API_KEY=your_api_key_here
```

## Using the Taktile Decision API

The main focus of this lecture is learning how to interact with the Taktile Decision API. See the Jupyter notebook `notebooks/call_taktile_api.ipynb` for a complete example.

### Quick Start

1. Open the notebook:
   ```bash
   jupyter notebook notebooks/call_taktile_api.ipynb
   ```

2. The notebook demonstrates:
   - How to set up API requests
   - How to call the decision endpoint
   - How to interpret API responses


### Model Inputs

The model expects 3 separate float inputs, each with shape `[None, 1]`:
- `age`
- `monthly_income`
- `days_past_due_30_59`

### Model Outputs

- **label**: Predicted class (0 or 1) as `tensor(int64)` with shape `[None]`
- **probabilities**: Class probabilities as `tensor(float)` with shape `[None, 2]`

### Training Data

The model was trained on the ["Give Me Some Credit" dataset from Kaggle](https://www.kaggle.com/c/GiveMeSomeCredit). For details on how the model was trained, see `scripts/train_onnx_model.py`.

## Project Structure

```
.
├── notebooks/
│   └── call_taktile_api.ipynb    # Main API usage example
├── scripts/
│   └── train_onnx_model.py        # Model training script (reference)
├── output/
│   └── models/
│       └── simple_lr_model.onnx   # Pre-trained model
├── data/
│   └── raw/                        # Kaggle dataset files
└── README.md
```

## Additional Resources

- [Taktile Documentation](https://docs.taktile.com)
- [Kaggle: Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit)