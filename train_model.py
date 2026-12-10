"""Train and report the two models from the Streamlit project."""

from pathlib import Path

from src.model_utils import load_dataset, train_models


if __name__ == "__main__":
    data_path = Path(__file__).resolve().parent / "data" / "ford.csv"
    df = load_dataset(data_path)
    one_hot, label = train_models(df)
    print(f"Rows: {len(df):,}")
    for result in (one_hot, label):
        print(f"\n{result.name}")
        for metric, value in result.metrics.items():
            print(f"{metric}: {value:,.4f}")

