# Agriculture Crop Yield Prediction

A machine learning project that predicts crop yield (in tons per hectare) using agriculture-related information such as region, soil type, crop, rainfall, temperature, fertilizer use, irrigation use, weather condition, and days to harvest.

## Project Overview

This project uses **Multiple Linear Regression** to estimate crop yield from multiple input features. It includes a Python model file and a Streamlit interface for entering crop and weather information and viewing a prediction.

## Features

- Takes agriculture-related inputs from the user.
- Uses multiple features to predict crop yield.
- Evaluates the regression model using:
  - R² score
  - Mean Absolute Error (MAE)
- Provides a Streamlit interface for interactive predictions.

## Input Features

- Region
- Soil type
- Crop
- Rainfall (mm)
- Temperature (°C)
- Fertilizer used
- Irrigation used
- Weather condition
- Days to harvest

**Prediction target:** `Yield_tons_per_hectare`

## Project Files

```text
agriculture_app/
├── agr icluturemodelui.py   # Streamlit user interface (use the exact filename in your folder)
├── agriculture_model.py     # Machine learning model
├── crop_yield.csv           # Dataset
├── requirements.txt         # Python dependencies
└── README.md                # Project documentation
```

> Note: The UI filename shown in the terminal was `agricluturemodelui.py` (without a space). If that is still the filename, use that exact spelling in the run command.

## Setup and Run

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd YOUR_REPOSITORY_FOLDER
```

### 2. Create and activate a virtual environment (recommended)

On macOS/Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
python3 -m pip install -r requirements.txt
```

### 4. Run the Streamlit app

Your terminal showed the UI filename as `agricluturemodelui.py`. If that is the exact filename in your folder, run:

```bash
python3 -m streamlit run agricluturemodelui.py
```

Make sure there is **no space** in the filename. The command should use the filename exactly as it appears in `ls`. Then open the local URL shown in the terminal (usually `http://localhost:8501`).

## Model Evaluation

The model is evaluated using the R² score and Mean Absolute Error (MAE). The actual scores depend on the dataset and the train-test split, so they are calculated when the model runs rather than hard-coded here.

## Dataset

The project expects a CSV file named `crop_yield.csv` in the project directory. Make sure you have permission to share the dataset before publishing it publicly on GitHub.

## Future Improvements

- Compare Linear Regression with Decision Tree, Random Forest, and other regression models.
- Improve input validation.
- Add visualizations for crop yield and model performance.
- Deploy the Streamlit application so it can be accessed through a public link.

## Disclaimer

Predictions are estimates based on the dataset used to train the model. They should not be treated as professional agricultural advice or as a guarantee of actual crop yield.
