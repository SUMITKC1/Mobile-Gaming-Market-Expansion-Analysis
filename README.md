# Mobile Gaming Market Expansion Analysis

A data-driven project analyzing mobile gaming markets using Kaggle datasets and in-app purchase data to identify growth regions, platform opportunities, and monetization potential. Includes ingestion, KPIs (DAU/MAU, ARPU, ARPPU), cohort/LTV analysis, and dashboard-ready outputs.

## Repository Structure
```
.
├── data/
│   └── market_data.csv          # placeholder, replace with Kaggle dataset
├── notebooks/
│   └── market_analysis.ipynb    # EDA + cohort analysis + segmentation + KPIs
├── dashboards/
│   ├── powerbi_dashboard.pbix   # Power BI dashboard (placeholder)
│   └── tableau_dashboard.twb    # Tableau dashboard (optional placeholder)
├── src/
│   └── market_analysis.py       # Python script for KPI calculations
├── README.md
├── requirements.txt
└── .gitignore
```

## Datasets
- Google Play Store Apps
- Mobile Games Revenue & Downloads

Assumed schema (columns):
- region
- platform
- month (YYYY-MM)
- daily_active_users (DAU)
- monthly_active_users (MAU)
- revenue
- paying_users
- feature_adoption_rate (optional)
- acquisition_cost (optional)

## Ingestion Workflow
Use the ingestion script to consolidate raw CSV/JSON/XLSX purchase data into the analysis schema. It maps countries→regions, devices→platforms, aggregates by region/platform/month, and estimates MAU/DAU when only payers exist.

- Default run:
```bash
python src/ingest_data.py
```
- With tuned assumptions (examples):
```bash
python src/ingest_data.py --funnel-conversion 0.18 --stickiness 0.22
```
- Custom inputs/outputs:
```bash
python src/ingest_data.py --inputs data/file1.csv data/file2.json --output data/market_data.csv
```

Assumptions when inferring MAU/DAU:
- paying_users / MAU ≈ funnel_conversion
- DAU / MAU ≈ stickiness

## Tech Stack
- Python: pandas, numpy, matplotlib, seaborn, jupyter
- BI: Power BI, Tableau
- Optional: SQL for data preparation

## KPIs
- DAU/MAU ratio: Activity intensity and stickiness.
- ARPU: Average Revenue Per User = revenue / MAU.
- ARPPU: Average Revenue Per Paying User = revenue / paying_users.
- Funnel conversion: paying_users / MAU.
- LTV (proxy): Cohort cumulative revenue / cohort size over time.

## Results (Example)
- Identified high-growth regions with 20%+ DAU increase and 15% higher ARPU.
- APAC showed strong payer conversion with improving ARPPU trends.
- Feature adoption rate correlated with LTV improvements in select cohorts.

## How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Ingest or prepare data to `data/market_data.csv` (see Ingestion Workflow).
3. Run the KPI script:
   ```bash
   python src/market_analysis.py
   ```
4. Explore the notebook:
   ```bash
   jupyter notebook notebooks/market_analysis.ipynb
   ```
5. Dashboards:
   - Power BI: open `dashboards/powerbi_dashboard.pbix` in Power BI Desktop and wire to `data/market_data.csv`.
   - Tableau: open `dashboards/tableau_dashboard.twb`, replace the data source, and build visuals.

## Notes
- The notebook and script generate dummy data if `data/market_data.csv` is missing so that visuals and KPIs still render.
- Replace placeholders with your own dashboard designs and publish to GitHub.
