# Import ML Monitoring Dashboard in Grafana

If the dashboard does not appear under **Dashboards**, import it manually:

1. In Grafana, click **"+ New"** (top right) → **"Import"**.
2. Click **"Upload JSON file"** and choose:
   - `dashboards/grafana_dashboard.json`
   - (from this project folder)
3. On the import screen, set **Prometheus** as the data source (if asked).
4. Click **"Import"**.

The **ML Model Monitoring Dashboard** will appear with panels for drift, accuracy, and predictions.
