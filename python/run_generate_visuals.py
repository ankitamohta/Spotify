from pathlib import Path
import pandas as pd

from kpi_calculations import compute_all_kpis
from data_visualization import generate_all_visualizations


def main():
    root = Path(__file__).resolve().parents[1]
    cleaned = root / 'data' / 'processed' / 'cleaned_data.csv'
    if not cleaned.exists():
        raise SystemExit(f"Cleaned data not found at {cleaned}")

    df = pd.read_csv(cleaned, parse_dates=['release_date'])
    kpis = compute_all_kpis(df)
    outputs = generate_all_visualizations(df, kpis)
    print('Generated visualizations:')
    for k, v in outputs.items():
        print(f" - {k}: {v}")


if __name__ == '__main__':
    main()
