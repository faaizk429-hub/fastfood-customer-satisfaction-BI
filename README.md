Fast Food Customer Satisfaction – Business Intelligence Project

Project Overview

This project analyses customer satisfaction and service experiences in fast-food restaurants using Python, sentiment analysis, statistical techniques and Microsoft Power BI.

Project Contents

* fastfood_pipeline.py – Python data processing and analysis pipeline.
* FastFood_Dashboard_v2_final.pbix – Final Power BI dashboard.
* FastFood_Dashboard.pbip – Power BI project file.
* FastFood_Dashboard.Report/ – Power BI report definition.
* FastFood_Dashboard.SemanticModel/ – Power BI semantic model.
* requirements.txt – Required Python libraries.

Technologies Used

* Python
* Pandas and NumPy
* SciPy
* Scikit-learn
* Statsmodels
* VADER Sentiment Analysis
* Microsoft Power BI

Installation

1. Install Python.
2. Download or clone this repository.
3. Open Command Prompt in the project folder.
4. Install the required libraries:

pip install -r requirements.txt

Running the Python Pipeline

The pipeline requires:

* The original customer reviews CSV file.
* An output folder where the processed datasets and analysis results will be saved.

Run this command from the project folder, replacing the example input path with the actual location of your CSV file:

python fastfood_pipeline.py "path/to/raw_reviews.csv" "output"

The pipeline generates processed datasets, statistical results and files for use in Power BI.

Note: The original input dataset is not included in this repository. You must have authorised access to the dataset to run the pipeline.

Power BI Dashboard

Open FastFood_Dashboard_v2_final.pbix using Microsoft Power BI Desktop to view the dashboard.

Project Purpose

The project demonstrates how business intelligence and data analytics can be used to understand customer satisfaction, identify service improvement areas and communicate findings through interactive visualisations.
