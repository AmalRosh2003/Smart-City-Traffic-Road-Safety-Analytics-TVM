# Smart City Traffic & Road Safety Analytics -- Thiruvananthapuram

**Author:** Muzzammil Mohd Firoz Ali\
**Mentor:** Maimuneesa Kazi

## Overview

An end-to-end data analytics project that explores road-accident
patterns in Thiruvananthapuram. The project combines Python-based data
cleaning and EDA, MySQL analysis, Power BI dashboards, and a Streamlit
application with separate user and administrator interfaces.

## Dataset

`tvm_road_accidents.csv` contains **7,000 accident records**, **22
columns**, and data from **12 locations**, covering **1 January 2024 to
31 December 2025**.

  Metric        Value
  ----------- -------
  Accidents     7,000
  Deaths          664
  Injuries      9,804
  Locations        12

## Tools & Technologies

**Python · Pandas · NumPy · Matplotlib · Seaborn · MySQL · SQL ·
SQLAlchemy · Power BI · Streamlit · Plotly**

## Project Workflow

1.  **Load data** -- import the CSV dataset into Python.
2.  **Clean and explore** -- inspect data types, missing values and
    duplicates; prepare fields for analysis.
3.  **Perform EDA** -- analyse accident patterns by location, cause,
    severity, vehicle, weather, road condition and time.
4.  **SQL analysis** -- use MySQL to run 11 queries, including
    aggregations, rankings and location-level comparisons.
5.  **Build dashboards** -- create overall and administrator Power BI
    dashboards.
6.  **Develop the app** -- build a Streamlit application with
    authentication, role-based access, data exploration, reporting and a
    traffic information chatbot.
7.  **Deliverables** -- prepare the project report and presentation.

## Dashboards & Application

### Power BI -- Overall Dashboard

![Power BI Overall Dashboard](screenshots/powerbi-overall-dashboard.png)

### Power BI -- Administrator Dashboard

![Power BI Administrator
Dashboard](screenshots/powerbi-admin-dashboard.png)

### Streamlit -- User Dashboard

![Streamlit User Dashboard](screenshots/streamlit-user-dashboard.png)

### Streamlit -- Administrator Dashboard

![Streamlit Administrator
Dashboard](screenshots/streamlit-admin-dashboard.png)

### Streamlit -- User Management

![Streamlit User Management](screenshots/streamlit-user-management.png)

The Streamlit app includes a **Traffic Assistant** chatbot for general
questions about traffic rules, road safety, traffic laws and their
history.

## Key Findings

-   **Kazhakkoottam** recorded the highest number of accidents
    (**1,012**).
-   **Overspeeding** was the most frequent recorded cause (**2,065**).
-   Accident severity: **4,052 Minor**, **2,371 Grievous**, and **577
    Fatal**.
-   Two-wheelers accounted for **3,575** accidents.
-   The dashboard reports an **8.24% fatal rate** and **14.82-minute
    average emergency response time**.

*Findings are descriptive summaries of this project dataset, not proof
of causation.*

## How to Run

**Requirements:** Python, MySQL 8+, and Power BI Desktop (for the
`.pbix` file).

``` bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd smart-city-traffic-road-safety

python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

Create the MySQL database and import the dataset into `tvm_accidents`:

``` sql
CREATE DATABASE tvm_road_accidents;
```

Configure database and chatbot credentials using local environment
variables or a `.env` file. **Never commit API keys or passwords.**

Run the Streamlit app from the directory containing its entry-point
file:

``` bash
streamlit run app.py
```

Open the `.pbix` dashboard in Power BI Desktop.

## Repository Contents

``` text
├── data/             # Accident dataset
├── python/           # Python EDA and cleaning
├── sql/              # MySQL queries
├── streamlit/        # Streamlit application
├── powerbi/          # Power BI report
├── screenshots/      # Dashboard and app screenshots
├── report/           # Project report
├── presentation/     # Project PPT
├── requirements.txt
└── README.md
```

*Folder and file names are a suggested layout; adjust them to match your
repository.*

## Author

**Muzzammil Mohd Firoz Ali**\
*Smart City Traffic & Road Safety Analytics -- Thiruvananthapuram*
