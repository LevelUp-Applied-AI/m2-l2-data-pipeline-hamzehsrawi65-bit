import os
import pandas as pd
import matplotlib.pyplot as plt


def load_data(filepath):
    """Load sales records from CSV. Returns a DataFrame."""
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} records from {filepath}")
    return df


def clean_data(df):
    """Handle missing values and fix data types. Returns a cleaned DataFrame."""
    df = df.copy()

    df["quantity"] = df["quantity"].fillna(df["quantity"].median())
    df["unit_price"] = df["unit_price"].fillna(df["unit_price"].median())

    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    df = df.dropna(subset=["quantity", "unit_price"], how="all")

    print(f"Cleaned data: {len(df)} records")
    return df


def add_features(df):
    """Add revenue and day_of_week columns. Returns an enriched DataFrame."""
    df = df.copy()

    df["revenue"] = df["quantity"] * df["unit_price"]
    df["day_of_week"] = df["date"].dt.day_name()

    return df


def generate_summary(df):
    """Compute summary statistics. Returns a dict."""
    summary = {
        "total_revenue": df["revenue"].sum(),
        "avg_order_value": df["revenue"].mean(),
        "top_category": df.groupby("product_category")["revenue"].sum().idxmax(),
        "record_count": len(df),
    }

    return summary


def create_visualizations(df, output_dir="output"):
    """Create and save 3 charts to output_dir."""

    os.makedirs(output_dir, exist_ok=True)

    # Revenue by category
    category_rev = df.groupby("product_category")["revenue"].sum()
    fig, ax = plt.subplots()
    category_rev.plot(kind="bar", ax=ax)
    ax.set_title("Revenue by Category")
    fig.savefig(f"{output_dir}/revenue_by_category.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Daily revenue trend
    daily_rev = df.groupby("date")["revenue"].sum().sort_index()
    fig, ax = plt.subplots()
    daily_rev.plot(kind="line", ax=ax)
    ax.set_title("Daily Revenue Trend")
    fig.savefig(f"{output_dir}/daily_revenue_trend.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Average order by payment method
    avg_payment = df.groupby("payment_method")["revenue"].mean()
    fig, ax = plt.subplots()
    avg_payment.plot(kind="barh", ax=ax)
    ax.set_title("Average Order by Payment Method")
    fig.savefig(f"{output_dir}/avg_order_by_payment.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    df = load_data("data/sales_records.csv")

    df = clean_data(df)

    df = add_features(df)

    summary = generate_summary(df)

    print("=== Summary ===")
    print(f"Total Revenue: {summary['total_revenue']}")
    print(f"Average Order Value: {summary['avg_order_value']}")
    print(f"Top Category: {summary['top_category']}")
    print(f"Record Count: {summary['record_count']}")

    create_visualizations(df)

    print("Pipeline complete.")


if __name__ == "__main__":
    main()