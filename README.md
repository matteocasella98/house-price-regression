# House price prediction with regularised regression

**Matteo Casella** · AI Engineering coursework at ProfessionAI

Elastic Net reduced test RMSE by **41.18%** compared with predicting the training mean. Five-fold cross-validation selected it before test scores were compared. Lasso had the lowest observed test error, but the difference was small.

[View the notebook](house_price_regression.ipynb) · [Run in Google Colab](https://colab.research.google.com/github/matteocasella98/house-price-regression/blob/main/house_price_regression.ipynb) · [Source CSV](https://proai-datasets.s3.eu-west-3.amazonaws.com/housing.csv)

## Data and design

The source file used for the submission contained 545 properties, 12 numeric predictors and the target `price`. Examples include area, bathrooms, parking and air conditioning. The study estimates property prices from attributes. It does not predict market movements over time.

- 436 training rows and 109 test rows, using random seed 42.
- Five-fold grid search on training data with mean squared error as the objective.
- Ridge and Lasso each use eight alpha values. Elastic Net uses seven alpha values and six L1 ratios.

## Results

| Model | Mean CV MSE | Test R² | Test RMSE |
| --- | ---: | ---: | ---: |
| Training mean | — | −0.0179 | 2,268,298 |
| Elastic Net | 1.07031e12 | 0.6479 | 1,334,136 |
| Ridge | 1.07221e12 | 0.6529 | 1,324,598 |
| Lasso | 1.07501e12 | 0.6538 | 1,322,783 |

Elastic Net used alpha 0.1 and an L1 ratio of 0.1. All three models retained 12 nonzero coefficients. Lasso reached the largest alpha tested (1,000). A wider grid could be explored on training data. The error units follow the source CSV.

The pipeline fits a fresh scaler inside each fold. Residual histograms and scatter plots show how errors vary with predicted price. This coursework revision reuses a previously inspected test split, so an independent assessment would require fresh data.

## Run

Use the Google Colab link above and run all cells, or create a local Python environment and run the following from the repository root.

```bash
python -m pip install -r requirements.txt
python -m jupyter lab house_price_regression.ipynb
```

The notebook reads the CSV directly over HTTPS. If the source is unavailable, set `URL` to a local copy of the same CSV. The dataset is not redistributed. The recorded run used Python 3.12.
