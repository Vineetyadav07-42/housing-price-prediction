# California House Price Prediction

An end-to-end machine learning project that predicts California house prices using **XGBoost**, with custom feature engineering, data preprocessing, FastAPI, Docker, CI/CD, and cloud deployment on Render.

## Live Demo

The trained model is deployed as a REST API using FastAPI and Docker on **Render**.

**Live API:** https://housing-price-prediction-sb3n.onrender.com

**Interactive API Documentation:** https://housing-price-prediction-sb3n.onrender.com/docs

The Swagger UI allows users to send house features and receive a predicted house value.

> Note: The application is hosted on Render's free tier. The initial request may take longer after a period of inactivity.

---

## Project Overview

The objective of this project is to build a machine learning regression system that predicts the **median house value** based on geographical, demographic, and housing-related features.

The project follows a complete machine learning and deployment workflow:

```text
Data
  ↓
Exploratory Data Analysis
  ↓
Feature Engineering
  ↓
Data Preprocessing
  ↓
Model Training
  ↓
Model Evaluation
  ↓
Hyperparameter Tuning
  ↓
Final Pipeline
  ↓
FastAPI
  ↓
Docker
  ↓
Automated Deployment
  ↓
Render Cloud Hosting
```

---

## Dataset

The project uses the **California Housing dataset**.

The target variable is:

```text
median_house_value
```

### Input Features

- `longitude`
- `latitude`
- `housing_median_age`
- `total_rooms`
- `total_bedrooms`
- `population`
- `households`
- `median_income`
- `ocean_proximity`

---

## Feature Engineering

A custom Scikit-learn transformer was created to generate additional features.

The transformer is implemented in:

```text
src/FE.py
```

### Rooms per Household

```python
rooms_per_households = total_rooms / households
```

### Bedrooms-to-Room Ratio

```python
bedrooms_room_ratio = total_bedrooms / total_rooms
```

### Population per Household

```python
population_per_households = population / households
```

The custom `FeatureEngineering` transformer is integrated directly into the final machine learning pipeline, ensuring that the same feature transformations are applied during both training and inference.

---

## Data Preprocessing

The preprocessing pipeline uses Scikit-learn's `ColumnTransformer`.

### Numerical Features

1. `SimpleImputer(strategy="median")`
2. `StandardScaler()`

### Categorical Features

The `ocean_proximity` feature is processed using:

1. `SimpleImputer(strategy="most_frequent")`
2. `OneHotEncoder()`

The preprocessing steps are included inside the final pipeline so that the same transformations are automatically applied when making predictions.

---

## Model Selection

Multiple regression models were evaluated using cross-validation.

| Model                   |       CV RMSE |      CV R² |
|-------------------------|--------------:|-----------:|
| Linear Regression       |     68,276.93 |     0.6516 |
| Decision Tree Regressor |     70,835.44 |     0.6244 |
| Random Forest Regressor |     51,041.82 |     0.8050 |
| **XGBoost Regressor**   | **48,128.46** | **0.8268** |

### Final Model

**XGBoost Regressor** performed best, achieving the lowest cross-validation RMSE and highest cross-validation R² among the evaluated models.

---

## Hyperparameter Tuning

`GridSearchCV` was used to tune the XGBoost model's hyperparameters.

The selected configuration was:

```python
XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=7,
    subsample=1,
    colsample_bytree=0.8
)
```

The final machine learning pipeline consists of:

```text
Feature Engineering
        ↓
Data Preprocessing
        ↓
XGBoost Regressor
```

The complete pipeline is saved using Joblib:

```text
models/final_pipeline.pkl
```

Saving the entire pipeline ensures that feature engineering and preprocessing are automatically applied during inference.

---

## Project Structure

```text
housing-price-prediction/
│
├── data/
│   └── housing.csv
│
├── models/
│   └── final_pipeline.pkl
│
├── notebooks/
│   ├── best_model_selection.ipynb
│   └── fine_tune_bestmodel.ipynb
│
├── src/
│   ├── __init__.py
│   ├── api.py
│   ├── FE.py
│   ├── preprocessing_model.py
│   └── training.py
│
├── .dockerignore
├── .gitignore
├── Dockerfile
├── README.md
└── requirements.txt
```

---

## Technologies Used

### Machine Learning

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Joblib
- GridSearchCV

### API Development

- FastAPI
- Pydantic
- Uvicorn

### Deployment & DevOps

- Docker
- Git
- GitHub
- Render
- CI/CD
- Automated Deployment

### Previous Deployment Infrastructure

- AWS EC2
- AWS ECR
- AWS Elastic IP
- GitHub Actions

---

## Running the Project Locally

### 1. Clone the Repository

```bash
git clone https://github.com/Vineetyadav07-42/housing-price-prediction.git
cd housing-price-prediction
```

### 2. Create a Virtual Environment

```powershell
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Train the Model

To train the model and generate the final pipeline:

```bash
python -m src.training
```

The trained pipeline will be saved to:

```text
models/final_pipeline.pkl
```

---

## Run the FastAPI Application

Start the API:

```bash
uvicorn src.api:app --reload
```

The API will run at:

```text
http://127.0.0.1:8000
```

Open the interactive Swagger documentation:

```text
http://127.0.0.1:8000/docs
```

---

## Making Predictions

The prediction endpoint is:

```text
POST /predict
```

### Example Request

```json
{
    "longitude": -122.23,
    "latitude": 37.88,
    "housing_median_age": 41,
    "total_rooms": 880,
    "total_bedrooms": 129,
    "population": 322,
    "households": 126,
    "median_income": 8.3252,
    "ocean_proximity": "NEAR BAY"
}
```

### Example Response

```json
{
    "predicted_house_value": 439603.90625
}
```

The prediction depends on the trained model and input features.

---

## Running with Docker

The application is containerized using Docker to ensure consistent execution across local and cloud environments.

### Build the Docker Image

```bash
docker build -t housing-price-api .
```

### Run the Container

```bash
docker run -p 8000:8000 housing-price-api
```

The API will then be available at:

```text
http://localhost:8000
```

Swagger documentation:

```text
http://localhost:8000/docs
```

### Docker Configuration

The Docker configuration includes:

- Python 3.12 slim base image.
- OpenMP runtime dependency for XGBoost.
- Installation of required Python dependencies.
- Dynamic port configuration using the `PORT` environment variable.
- Thread limits for efficient resource utilization.
- Containerized FastAPI application served using Uvicorn.

---

## CI/CD Pipeline

The project uses Render's GitHub integration to automate the build and deployment process.

When changes are pushed to the `main` branch, Render automatically builds and deploys the updated Docker application.

```text
Code Push to GitHub
        ↓
Render Auto-Deploy
        ↓
Build Docker Image
        ↓
Install Dependencies
        ↓
Deploy Docker Container
        ↓
Start FastAPI Application
        ↓
Live REST API
```

This eliminates the need to manually build Docker images and redeploy the application after every code change.

---

## Cloud Deployment

The application is deployed as a Docker-based web service on **Render**.

### Deployment Architecture

```text
GitHub Repository
        ↓
Render Automated Deployment
        ↓
Docker Build
        ↓
Render Web Service
        ↓
Docker Container
        ↓
FastAPI
        ↓
Saved XGBoost Pipeline
        ↓
House Price Prediction
```

### Deployment Configuration

| Component          | Configuration                |
|--------------------|------------------------------|
| Cloud Platform     | Render                       |
| Service Type       | Web Service                  |
| Runtime            | Docker                       |
| Deployment Branch  | main                         |
| API Framework      | FastAPI                      |
| Application Server | Uvicorn                      |
| Port               | Dynamic environment variable |
| Deployment Method  | GitHub Auto-Deploy           |
| Hosting Plan       | Free                         |

### Live Application

**API:** https://housing-price-prediction-sb3n.onrender.com

**Swagger UI:** https://housing-price-prediction-sb3n.onrender.com/docs

The application is accessible through a public HTTPS endpoint provided by Render.

---

## Deployment History

The project was originally deployed on AWS using:

- **AWS ECR** for storing Docker images.
- **AWS EC2** for hosting the containerized application.
- **AWS Elastic IP** for a stable public IP address.
- **GitHub Actions** for automated CI/CD.

The application was subsequently migrated to Render to reduce hosting costs and simplify deployment infrastructure.

The migration retained the existing machine learning pipeline, FastAPI application, Docker containerization and automated deployment capabilities.

---

## Key Machine Learning & Engineering Concepts

This project demonstrates practical knowledge of:

- Exploratory Data Analysis
- Regression
- Feature Engineering
- Missing Value Imputation
- Feature Scaling
- One-Hot Encoding
- Scikit-learn Pipelines
- Column Transformers
- Cross-Validation
- Hyperparameter Tuning
- XGBoost
- Linear Regression
- Random Forest Regressor
- Decision Tree Regressor
- GridSearchCV
- Model Evaluation
- Model Serialization with Joblib
- REST API Development
- Pydantic Data Validation
- Docker Containerization
- CI/CD
- Automated Cloud Deployment
- Cloud Infrastructure Migration
- AWS EC2 and ECR
- GitHub Actions
- Render
- Git & GitHub

---

## Future Improvements

- Add automated unit and integration tests.
- Add API logging.
- Add model monitoring.
- Add data validation.
- Add model versioning.
- Add authentication.
- Build an interactive web-based frontend.
- Improve cloud infrastructure and scalability.

---

## Author

**Vineet Yadav**

Machine Learning / ML Engineering Portfolio Project

**GitHub:** https://github.com/Vineetyadav07-42