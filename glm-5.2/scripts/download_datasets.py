"""Download sample datasets for MLForge examples.

Usage:
    /usr/bin/python3 scripts/download_datasets.py
    /usr/bin/python3 scripts/download_datasets.py --dataset titanic
"""
from __future__ import annotations
import argparse, os, sys
from pathlib import Path


def download_titanic(output_dir: Path):
    try:
        import seaborn as sns
        df = sns.load_dataset("titanic")
        df.to_csv(output_dir / "titanic.csv", index=False)
        print(f"Titanic dataset saved to {output_dir / 'titanic.csv'} ({len(df)} rows)")
    except ImportError:
        os.system(f"{sys.executable} -m pip install seaborn -q")
        import seaborn as sns
        df = sns.load_dataset("titanic")
        df.to_csv(output_dir / "titanic.csv", index=False)
        print(f"Titanic dataset saved to {output_dir / 'titanic.csv'} ({len(df)} rows)")


def download_adult_income(output_dir: Path):
    import urllib.request, pandas as pd
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
    columns = ["age","workclass","fnlwgt","education","education_num","marital_status",
               "occupation","relationship","race","sex","capital_gain","capital_loss",
               "hours_per_week","native_country","income"]
    output_path = output_dir / "adult_income.csv"
    try:
        print(f"Downloading Adult Income dataset...")
        urllib.request.urlretrieve(url, output_path)
        df = pd.read_csv(output_path, names=columns, skipinitialspace=True, na_values="?")
        df.to_csv(output_path, index=False)
        print(f"Adult Income dataset saved to {output_path} ({len(df)} rows)")
    except Exception as e:
        print(f"Could not download Adult Income dataset: {e}")


def generate_house_prices(output_dir: Path):
    import numpy as np, pandas as pd
    rng = np.random.RandomState(42)
    n = 1000
    sqft = rng.uniform(800, 4000, n)
    bedrooms = rng.randint(1, 6, n)
    bathrooms = rng.randint(1, 4, n)
    age = rng.uniform(0, 50, n)
    price = 150*sqft + 20000*bedrooms + 15000*bathrooms - 2000*age + rng.normal(0, 10000, n)
    df = pd.DataFrame({"sqft": sqft.round(0), "bedrooms": bedrooms, "bathrooms": bathrooms,
                       "age": age.round(1), "neighborhood": rng.choice(["Downtown","Suburbs","Riverside"], n),
                       "price": price.round(0)})
    output_path = output_dir / "house_prices.csv"
    df.to_csv(output_path, index=False)
    print(f"House Prices dataset saved to {output_path} ({len(df)} rows)")


def main():
    parser = argparse.ArgumentParser(description="Download sample datasets for MLForge")
    parser.add_argument("--dataset", choices=["titanic","adult_income","house_prices","all"], default="all")
    parser.add_argument("--output-dir", default="datasets")
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    datasets = {"titanic": download_titanic, "adult_income": download_adult_income, "house_prices": generate_house_prices}
    if args.dataset == "all":
        for name, func in datasets.items():
            print(f"\n--- {name} ---")
            func(output_dir)
    else:
        datasets[args.dataset](output_dir)
    print("\nDataset download complete!")


if __name__ == "__main__":
    main()
