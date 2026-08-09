# 🌾 AgriCast — Explainable ML for 7-Day Agricultural Price Forecasting

> **An end-to-end data engineering and machine learning platform for forecasting agricultural mandi prices using historical market data, weather signals, time-series features, automated validation, explainable AI, PostgreSQL, FastAPI, Airflow, and Streamlit.**

AgriCast transforms raw agricultural market and weather data into actionable **7-day price forecasts** for crops and markets across India.

The project is designed as a production-oriented ML pipeline rather than a standalone notebook, combining **data engineering, automated orchestration, machine learning, explainability, API development, database integration, and an interactive dashboard**.

---

## 📌 Project Highlights

- 📊 Processes **~942K agricultural market records**
- 🌦️ Combines historical market prices with weather features
- 🤖 Uses **LightGBM regression** for price-return forecasting
- 🔮 Produces a **7-day agricultural price forecast**
- 🧪 Performs automated data validation with **Pandera**
- 🔍 Provides model explainability using **SHAP**
- ⚙️ Orchestrates the ML pipeline with **Apache Airflow**
- 🗄️ Stores processed market data in **PostgreSQL**
- 🚀 Exposes predictions through a **FastAPI REST API**
- 📈 Provides an interactive **Streamlit dashboard**
- 🐳 Uses Docker for reproducible infrastructure
- 📦 Uses serialized models and feature metadata for inference
- 🏗️ Follows a modular data-engineering / ML architecture

---

# 🎯 Problem Statement

Agricultural commodity prices are affected by several interacting factors including:

- Historical prices
- Recent price movements
- Market arrivals
- Weather conditions
- Seasonal patterns
- Location
- Crop variety
- Calendar effects

Traditional approaches often rely only on historical price values.

AgriCast combines **market, temporal, and weather signals** to build a machine-learning forecasting pipeline capable of generating a short-term price outlook.

The objective is not only to predict prices, but also to provide an **interpretable and usable forecasting system** through an API and dashboard.

---

# 🧠 Solution Overview

AgriCast follows this workflow:

```text
                    ┌─────────────────────┐
                    │   Raw Market Data   │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │  Data Validation     │
                    │     Pandera          │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │   Data Cleaning      │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Feature Engineering │
                    │ Price + Weather +   │
                    │ Temporal Features   │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │     LightGBM        │
                    │  Return Forecasting │
                    └──────────┬──────────┘
                               │
                    ┌──────────┴──────────┐
                    ▼                     ▼
          ┌─────────────────┐    ┌─────────────────┐
          │ SHAP Explain-   │    │  PostgreSQL     │
          │ ability         │    │  Market Data    │
          └─────────────────┘    └────────┬────────┘
                                          │
                                          ▼
                                  ┌─────────────────┐
                                  │    FastAPI      │
                                  │   REST API      │
                                  └────────┬────────┘
                                           │
                                           ▼
                                  ┌─────────────────┐
                                  │    Streamlit    │
                                  │    Dashboard    │
                                  └─────────────────┘