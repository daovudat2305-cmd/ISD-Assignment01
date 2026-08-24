
## 1. Overview
This repository contains the complete implementation of a small-scale intelligent system. The project follows the core philosophy of the course: *Understand → Represent → Implement → Experiment → Apply*.

It consists of two parallel modules:
*   **System 1: Healthcare Module (Diabetes Risk Prediction):** Uses a Gradient Boosting Classifier to predict the likelihood of diabetes based on diagnostic measurements.
*   **System 2: Real Estate Module (Housing Price Estimation):** Uses a Random Forest Regressor to estimate the market price of properties in Vietnam based on structural attributes and location.

Both models are deployed as a responsive web application (compatible with Desktop and Mobile) using the Flask framework.

## 2. Prerequisites
Make sure you have **Python 3.x** installed on your machine. You will need the following Python libraries to run the notebooks and the web application:
*   `Flask`
*   `scikit-learn`
*   `pandas`
*   `numpy`
*   `matplotlib`
*   `seaborn`

You can install all required dependencies using pip:
```bash
pip install Flask scikit-learn pandas numpy matplotlib seaborn
