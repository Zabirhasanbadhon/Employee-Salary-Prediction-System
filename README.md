<div align="center">

# 💼 Employee Salary Prediction System

*Train, compare and predict, all from one desktop app.*

![Python](https://img.shields.io/badge/Python-3.10%2B-16A36A?logo=python&logoColor=white)
![UI](https://img.shields.io/badge/UI-CustomTkinter-087A50)
![ML](https://img.shields.io/badge/ML-scikit--learn-16A36A?logo=scikitlearn&logoColor=white)
![Database](https://img.shields.io/badge/Database-SQLite-087A50?logo=sqlite&logoColor=white)

[Features](#-features) • [Quick start](#-quick-start) • [Dataset](#-dataset) • [How it works](#-how-it-works) • [Roadmap](#-roadmap)

</div>

---

## 📖 Overview

Salary Prediction System is a Python desktop application that estimates annual and monthly salary from employee information. It trains several regression models on your data, picks one by cross-validation and stores saved predictions locally.

## ✨ Features

| Module | What you can do |
|---|---|
| 📊 **Dashboard** | View salary statistics, charts and recent predictions |
| 🎯 **Salary Prediction** | Get annual, monthly and range estimates, save them and export a PDF |
| 📁 **Bulk Prediction** | Predict from CSV or Excel and export the results |
| 🧠 **ML Model Center** | Upload a CSV, train and compare models |
| 🕘 **Prediction History** | Search, delete and export saved predictions |

## 🚀 Quick start

**Windows, Python 3.10 or newer.** Open a terminal in the project folder:

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

Then:

1. Open **ML Model Center** and train a model.
2. Go to **Salary Prediction** and enter the employee details.
3. Click **Predict salary**, then save or export the result.

## 🗂 Dataset

Training needs a CSV with these columns and at least 30 unique rows:

| Column | Meaning |
|---|---|
| `age` | Age in years |
| `experience` | Years of experience |
| `education` | Education level |
| `job_title` | Job title |
| `department` | Department |
| `employment_type` | Full-Time, Part-Time, Contract or Freelance |
| `company_size` | Small, Medium or Large |
| `location` | On-site, Hybrid or Remote |
| `salary` | Annual salary, in one currency |

No data yet? Click **Train on synthetic sample**. It generates 600 made-up rows for demonstration.

## 🧱 Project structure

```text
SalaryPredict-AI/
├── main.py              # Application
├── requirements.txt     # Dependencies
├── README.md
├── data/                # Sample data (created automatically)
├── models/              # Trained model (created automatically)
└── database/            # SQLite database (created automatically)
```

## 🛠 Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError` | Activate `venv`, then run `pip install -r requirements.txt` |
| Dataset is missing columns | Match the column names listed under Dataset |
| Model cannot be loaded | Train it again in ML Model Center |

## 🗺 Roadmap

- [ ] Employee management
- [ ] Analytics page with filters
- [ ] What-if analysis
- [ ] Settings, backup and restore
- [ ] Column mapping
- [ ] Loading other model files and notifications

## ⚠️ Disclaimer

Predictions are statistical estimates, not salary offers or professional advice. Synthetic data does not reflect any real job market. Only open model files you created yourself.

## 👨‍💻 Developer

<p align="center">
  <b>Zabir Hasan</b>
  <br />
  Python Developer | Machine Learning Enthusiast
  <br />
  🌐 <a href="https://www.zabirhasan.com">www.zabirhasan.com</a>
</p>

