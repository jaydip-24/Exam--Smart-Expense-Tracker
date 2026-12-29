import os
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "expenses.csv")
CATEGORIES = ["Food", "Transport", "Utilities", "Entertainment", "Shopping", "Health"]
COLUMNS = ["Date", "Amount", "Category", "Description"]


class ExpenseTracker:

    def __init__(self, file_path=DATA_FILE):
        self.file_path = file_path
        self.data = self.load_data()

    def load_data(self):
        try:
            df = pd.read_csv(self.file_path)
        except (FileNotFoundError, pd.errors.EmptyDataError):
            print("No old data found. Starting fresh.")
            df = pd.DataFrame(columns=COLUMNS)

        missing = [c for c in COLUMNS if c not in df.columns]
        if missing:
            raise SystemExit(f"CSV is missing columns: {missing}")

        total_rows = len(df)
        df["Date"] = pd.to_datetime(df["Date"], format="%Y-%m-%d", errors="coerce")
        df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")
        df["Category"] = df["Category"].astype(str).str.strip().str.title()
        df["Description"] = df["Description"].fillna("No description")

        valid = (df["Date"].notna() & np.isfinite(df["Amount"])
                 & (df["Amount"] > 0) & df["Category"].isin(CATEGORIES))
        df = df[valid].reset_index(drop=True)
        if total_rows > len(df):
            print(f"Removed {total_rows - len(df)} wrong row(s).")
        return df[COLUMNS]

    def save_data(self):
        self.data.to_csv(self.file_path, index=False, date_format="%Y-%m-%d")

    def add_expense(self, date, amount, category, description):
        date = pd.to_datetime(date, format="%Y-%m-%d")
        amount = float(amount)
        category = category.strip().title()
        if not np.isfinite(amount) or amount <= 0:
            raise ValueError("Amount must be a positive number.")
        if category not in CATEGORIES:
            raise ValueError(f"Category must be one of {CATEGORIES}")

        row = pd.DataFrame([[date, amount, category, description or "No description"]],
                           columns=COLUMNS)
        self.data = row if self.data.empty else pd.concat([self.data, row], ignore_index=True)
        self.save_data()

    def get_summary(self):
        if self.data.empty:
            return None
        amounts = self.data["Amount"].to_numpy(dtype=float)
        categories = self.data["Category"].to_numpy()
        by_category = {}
        for name in np.unique(categories):
            values = amounts[categories == name]
            by_category[str(name)] = {
                "total": np.sum(values),
                "average": np.mean(values),
                "percent": np.sum(values) / np.sum(amounts) * 100,
            }
        return {"count": amounts.size, "total": np.sum(amounts),
                "average": np.mean(amounts), "highest": np.max(amounts),
                "by_category": by_category}

    def filter_expenses(self, condition):
        df = self.data
        if "category" in condition:
            df = df[df["Category"] == condition["category"].strip().title()]
        if "start_date" in condition:
            df = df[df["Date"] >= pd.to_datetime(condition["start_date"])]
        if "end_date" in condition:
            df = df[df["Date"] <= pd.to_datetime(condition["end_date"])]
        if "min_amount" in condition:
            df = df[df["Amount"] >= condition["min_amount"]]
        if "max_amount" in condition:
            df = df[df["Amount"] <= condition["max_amount"]]
        return df

    def monthly_totals(self):
        return self.data.groupby(self.data["Date"].dt.strftime("%Y-%m"))["Amount"].sum()

    def generate_report(self):
        summary = self.get_summary()
        if summary is None:
            print("No expenses to report.")
            return
        monthly = self.monthly_totals()
        top = max(summary["by_category"], key=lambda c: summary["by_category"][c]["total"])

        print("\n========== EXPENSE REPORT ==========")
        print(f"Number of expenses      : {summary['count']}")
        print(f"Total spending          : {summary['total']:.2f}")
        print(f"Average expense         : {summary['average']:.2f}")
        print(f"Highest expense         : {summary['highest']:.2f}")
        print(f"Monthly average spending: {np.mean(monthly.to_numpy()):.2f}")
        print(f"Top category            : {top}")
        print(f"Top month               : {monthly.idxmax()}")
        print("\nCategory-wise spending:")
        for name, info in summary["by_category"].items():
            print(f"  {name:<14} total {info['total']:>10.2f} | "
                  f"avg {info['average']:>8.2f} | {info['percent']:5.1f}%")
        print("\nMonthly spending:")
        for month, total in monthly.items():
            print(f"  {month}: {total:.2f}")

    def visualize(self):
        if self.data.empty:
            print("No data to plot.")
            return
        sns.set_theme(style="whitegrid")
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        by_cat = self.data.groupby("Category")["Amount"].sum().sort_values(ascending=False)
        daily = self.data.groupby("Date")["Amount"].sum()
        colors = dict(zip(by_cat.index, sns.color_palette("Set2", len(by_cat))))

        ax = axes[0, 0]
        sns.barplot(x=by_cat.index, y=by_cat.values, hue=by_cat.index,
                    palette=colors, legend=False, ax=ax)
        ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()],
                  labels=list(colors), title="Category")
        ax.set(title="Total Expenses by Category", xlabel="Category", ylabel="Amount")
        ax.tick_params(axis="x", rotation=30)

        ax = axes[0, 1]
        ax.plot(daily.index, daily.values, marker="o", label="Daily spending")
        ax.set(title="Spending Trend Over Time", xlabel="Date", ylabel="Amount")
        ax.tick_params(axis="x", rotation=30)
        ax.legend()

        ax = axes[1, 0]
        wedges, _, _ = ax.pie(by_cat.values, autopct="%1.1f%%", startangle=90,
                              colors=list(colors.values()))
        ax.legend(wedges, by_cat.index, title="Category",
                  loc="center left", bbox_to_anchor=(0.95, 0.5))
        ax.set_title("Spending Distribution by Category")

        ax = axes[1, 1]
        sns.histplot(self.data["Amount"], bins=10, kde=True, label="Expenses", ax=ax)
        ax.set(title="Frequency of Expense Amounts", xlabel="Amount", ylabel="Frequency")
        ax.legend()

        plt.tight_layout()
        path = os.path.join(BASE_DIR, "expense_charts.png")
        plt.savefig(path, dpi=120)
        print(f"Charts saved to {path}")
        plt.show()


def ask(prompt, convert, error, optional=False):
    while True:
        text = input(prompt).strip()
        if optional and not text:
            return None
        try:
            return convert(text)
        except ValueError:
            print(f"Wrong input. {error}")


def to_date(text):
    datetime.strptime(text, "%Y-%m-%d")
    return text


def to_amount(text):
    value = float(text)
    if not np.isfinite(value) or value <= 0:
        raise ValueError
    return value


def to_category(text):
    if text.title() not in CATEGORIES:
        raise ValueError
    return text.title()


def input_expense(tracker):
    date = ask("Date (YYYY-MM-DD): ", to_date, "Write date like 2026-12-29.")
    amount = ask("Amount: ", to_amount, "Enter a number more than 0.")
    print("Categories:", ", ".join(CATEGORIES))
    category = ask("Category: ", to_category, "Pick one from the list.")
    description = input("Description: ").strip()
    tracker.add_expense(date, amount, category, description)
    print("Expense saved.")


def input_filter(tracker):
    print("Press Enter to skip.")
    answers = {
        "category": ask("Category: ", to_category, "Pick a correct category.", True),
        "start_date": ask("Start date: ", to_date, "Use YYYY-MM-DD.", True),
        "end_date": ask("End date: ", to_date, "Use YYYY-MM-DD.", True),
        "min_amount": ask("Minimum amount: ", to_amount, "Enter a number more than 0.", True),
        "max_amount": ask("Maximum amount: ", to_amount, "Enter a number more than 0.", True),
    }
    condition = {k: v for k, v in answers.items() if v is not None}
    result = tracker.filter_expenses(condition)
    print(result.to_string(index=False) if not result.empty else "Nothing found.")


def show_summary(tracker):
    summary = tracker.get_summary()
    if summary is None:
        print("No expenses yet.")
        return
    print(f"Total: {summary['total']:.2f} | Average: {summary['average']:.2f}")
    for name, info in summary["by_category"].items():
        print(f"  {name}: {info['total']:.2f}")


def main():
    tracker = ExpenseTracker()
    actions = {
        "1": ("Add expense", input_expense),
        "2": ("Show summary", show_summary),
        "3": ("Filter expenses", input_filter),
        "4": ("Generate report", ExpenseTracker.generate_report),
        "5": ("Show charts", ExpenseTracker.visualize),
    }
    while True:
        print("\n===== SMART EXPENSE TRACKER =====")
        for key, (label, _) in actions.items():
            print(f"{key}. {label}")
        print("6. Exit")
        choice = input("Enter your choice: ").strip()
        if choice == "6":
            print("Goodbye!")
            break
        if choice in actions:
            actions[choice][1](tracker)
        else:
            print("Wrong choice. Enter 1 to 6.")


if __name__ == "__main__":
    main()