import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import warnings

warnings.filterwarnings("ignore")

try:
    plt.style.use("seaborn")
except OSError:
    plt.style.use("default")
sns.set_palette("husl")


def load_dataset(csv_path: str | None = None) -> pd.DataFrame:
    """Load dataset from CSV if provided, otherwise return Iris dataset as DataFrame."""
    if csv_path:
        try:
            print(f"Trying to read CSV file: {csv_path}")
            df = pd.read_csv(csv_path)
            print("CSV loaded successfully.")
            return df
        except FileNotFoundError:
            print("CSV file not found. Falling back to Iris dataset.")
        except Exception as e:
            print(f"Error reading CSV (falling back to Iris). Error: {e}")

    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df["species"] = iris.target_names[iris.target]
    print("Loaded Iris dataset.")
    return df


def explore_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Print basic info and drop missing rows if any."""
    print("\n--- Exploring Data ---")
    print("\nFirst five rows:")
    print(df.head())
    print("\nDataframe info:")
    df.info()  # prints info directly
    print("\nMissing values per column:")
    print(df.isnull().sum())
    total_missing = df.isnull().sum().sum()
    if total_missing > 0:
        print(f"\nFound {total_missing} missing values. Dropping rows with missing values...")
        df = df.dropna().reset_index(drop=True)
    else:
        print("\nNo missing values found.")
    return df


def basic_analysis(df: pd.DataFrame, categorical_column: str | None = None) -> None:
    """Print summary statistics and grouped means if categorical column supplied."""
    print("\n--- Basic Data Analysis ---")
    print("\nSummary statistics:")
    print(df.describe(include="all"))
    if categorical_column and categorical_column in df.columns:
        print(f"\nGrouping by '{categorical_column}' and showing mean:")
        grouped = df.groupby(categorical_column).mean(numeric_only=True).round(3)
        print(grouped)
    else:
        print("\nNo valid categorical column provided for grouping.")
        for col in ["species", "category", "region", "department"]:
            if col in df.columns:
                print(f"\nDetected categorical column '{col}':")
                print(df[col].value_counts())
                break


def create_visualizations(df: pd.DataFrame) -> None:
    """Create simple line, bar, histogram, and scatter plots."""
    print("\n--- Creating Visualizations ---")
    cat_col = None
    for c in ["species", "category", "region", "department"]:
        if c in df.columns:
            cat_col = c
            break

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols:
        print("No numeric columns found.")
        return

    first_num = numeric_cols[0]
    
    # Create a single figure with 4 subplots
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Plot 1: Line chart
    df_sorted = df.sort_values(by=first_num).reset_index(drop=True)
    axes[0, 0].plot(df_sorted.index, df_sorted[first_num], marker="o", label=first_num)
    axes[0, 0].set_xlabel("Sample index (sorted by " + first_num + ")")
    axes[0, 0].set_ylabel(first_num)
    axes[0, 0].set_title(f"Trend: {first_num} across samples")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)
    
    # Plot 2: Bar chart
    if cat_col:
        second_num = numeric_cols[1] if len(numeric_cols) > 1 else numeric_cols[0]
        means = df.groupby(cat_col)[second_num].mean()
        means.plot(kind="bar", ax=axes[0, 1])
        axes[0, 1].set_title(f"Average {second_num} by {cat_col}")
        axes[0, 1].set_xlabel(cat_col)
        axes[0, 1].set_ylabel(f"Average {second_num}")
        axes[0, 1].tick_params(axis='x', rotation=45)
    else:
        means = df[numeric_cols].mean()
        means.plot(kind="bar", ax=axes[0, 1])
        axes[0, 1].set_title("Mean of numeric columns")
        axes[0, 1].set_ylabel("Mean value")
    
    # Plot 3: Histogram
    axes[1, 0].hist(df[first_num], bins=20, edgecolor="black", alpha=0.7)
    axes[1, 0].set_title(f"Histogram of {first_num}")
    axes[1, 0].set_xlabel(first_num)
    axes[1, 0].set_ylabel("Frequency")
    
    # Plot 4: Scatter plot
    if len(numeric_cols) >= 2:
        x_col, y_col = numeric_cols[0], numeric_cols[1]
        if cat_col:
            sns.scatterplot(data=df, x=x_col, y=y_col, hue=cat_col, s=60, ax=axes[1, 1])
            axes[1, 1].set_title(f"{x_col} vs {y_col} (colored by {cat_col})")
        else:
            axes[1, 1].scatter(df[x_col], df[y_col], s=40, alpha=0.7)
            axes[1, 1].set_title(f"{x_col} vs {y_col}")
        axes[1, 1].set_xlabel(x_col)
        axes[1, 1].set_ylabel(y_col)
    else:
        axes[1, 1].text(0.5, 0.5, "Not enough numeric columns\nfor scatter plot", 
                       ha='center', va='center', transform=axes[1, 1].transAxes)
        axes[1, 1].set_title("Scatter Plot")
    
    plt.tight_layout()
    plt.show()


def main() -> None:
    """Main entry point."""
    print("Data analysis started")
    df = load_dataset()
    df = explore_dataset(df)
    basic_analysis(df, "species")
    create_visualizations(df)
    print("\nData analysis complete")


if __name__== "__main__":
    main()