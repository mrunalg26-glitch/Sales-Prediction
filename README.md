# Sales Prediction using Python

## About the Project

I developed this project as part of my CodeAlpha Data Science Internship.

The aim of this project is to predict sales based on advertising spending on different platforms such as TV, Radio, and Newspaper.

## Dataset

The dataset used in this project is the Advertising dataset.

It contains information about:

- TV advertising
- Radio advertising
- Newspaper advertising
- Sales

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Project Steps

In this project, I:

- Loaded the advertising dataset using Pandas.
- Explored the dataset.
- Checked for missing values.
- Checked for duplicate records.
- Removed duplicate records.
- Selected advertising features.
- Split the data into training and testing sets.
- Trained a Linear Regression model.
- Predicted sales using the test data.
- Evaluated the model using MAE, RMSE, and R² Score.
- Analyzed the relationship between advertising and sales.
- Created different visualizations.

## Machine Learning Model

I used **Linear Regression** to predict sales from advertising expenditure.

## Model Evaluation

The model was evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

## Visualizations

The project includes:

- Actual vs Predicted Sales
- TV Advertising vs Sales
- Radio Advertising vs Sales
- Newspaper Advertising vs Sales
- Correlation Heatmap

## How to Run

Install the required libraries:

```bash
pip install -r requirements.txt