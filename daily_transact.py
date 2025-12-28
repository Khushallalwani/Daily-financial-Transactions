import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style="whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


class TransactionAnalyzer:
    def __init__(self, file_path):
        self.df = pd.read_csv(file_path)
        self.clean_data()

    # -------------------- Data Cleaning --------------------
    def clean_data(self):
        self.df['Date'] = pd.to_datetime(
            self.df['Date'], dayfirst=True, errors='coerce'
        )
        self.df.dropna(subset=['Date', 'Amount'], inplace=True)

        self.df['Amount'] = self.df['Amount'].astype(float)
        self.df.rename(columns={"Income/Expense": "Type"}, inplace=True)

        self.df['Type'] = (
            self.df['Type'].str.strip().str.capitalize()
        )

        self.df.drop_duplicates(inplace=True)

    # -------------------- Summary Statistics --------------------
    def summary_statistics(self):
        print("Summary statistics:\n", self.df['Amount'].describe())
        print("\nTransaction Mode Counts:\n", self.df['Mode'].value_counts())
        print("\nTop Categories:\n", self.df['Category'].value_counts().head())

    # -------------------- Distribution Plots --------------------
    def plot_amount_distribution(self):
        plt.figure()
        sns.histplot(self.df['Amount'], bins=50, kde=True)
        plt.title('Distribution of Transaction Amounts')
        plt.xlabel('Amount')
        plt.ylabel('Frequency')
        plt.show()

    # -------------------- Categorical Analysis --------------------
    def plot_top_categories(self):
        plt.figure()
        sns.countplot(
            data=self.df,
            x='Category',
            order=self.df['Category'].value_counts().head(5).index
        )
        plt.title('Transaction Count by Top Categories')
        plt.xticks(rotation=45)
        plt.show()

    def plot_top_subcategories(self):
        plt.figure()
        sns.countplot(
            data=self.df,
            x='Subcategory',
            order=self.df['Subcategory'].value_counts().head(10).index
        )
        plt.title('Top 10 Subcategories')
        plt.xticks(rotation=90)
        plt.show()

    def plot_income_vs_expense(self):
        plt.figure()
        sns.countplot(data=self.df, x='Type')
        plt.title('Income vs Expense Count')
        plt.show()

    # -------------------- Boxplots --------------------
    def boxplot_by_category(self):
        plt.figure()
        sns.boxplot(
            data=self.df,
            x='Amount',
            y='Category',
            order=self.df['Category'].value_counts().head(5).index
        )
        plt.title("Boxplot of Amount by Top Categories")
        plt.show()

    def boxplot_by_subcategory(self):
        plt.figure()
        sns.boxplot(
            data=self.df,
            x='Amount',
            y='Subcategory',
            order=self.df['Subcategory'].value_counts().head(10).index
        )
        plt.title("Boxplot of Amount by Top Subcategories")
        plt.show()

    def boxplot_by_type(self):
        plt.figure()
        sns.boxplot(data=self.df, x='Amount', y='Type')
        plt.title("Boxplot of Amount by Type")
        plt.show()

    # -------------------- Time Series Analysis --------------------
    def monthly_trend(self):
        monthly = self.df.resample('ME', on='Date')['Amount'].sum()

        plt.figure()
        plt.plot(monthly.index, monthly.values, marker='o')
        plt.title("Monthly Transaction Amounts")
        plt.xlabel("Month")
        plt.ylabel("Total Amount")
        plt.grid(True)
        plt.show()

    def daily_trend(self):
        daily = self.df.groupby(self.df['Date'].dt.date)['Amount'].sum()

        plt.figure()
        plt.plot(daily.index, daily.values, marker='.')
        plt.title("Daily Transaction Amounts")
        plt.xlabel("Date")
        plt.ylabel("Total Amount")
        plt.xticks(rotation=45)
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    # -------------------- Final Financial Report --------------------
    def final_report(self):
        total_income = self.df[self.df['Type'] == 'Income']['Amount'].sum()
        total_expense = self.df[self.df['Type'] == 'Expense']['Amount'].sum()

        print("\n📋 Final Report Summary:")
        print(f"• Total Transactions: {len(self.df)}")
        print(f"• Total Income: ₹{total_income:.2f}")
        print(f"• Total Expense: ₹{total_expense:.2f}")
        print(f"• Net Savings: ₹{total_income - total_expense:.2f}")
        print(f"• Most Common Mode: {self.df['Mode'].value_counts().idxmax()}")
        print(
            f"• Top Expense Category: "
            f"{self.df[self.df['Type'] == 'Expense']['Category'].value_counts().idxmax()}"
        )
        print(
            f"• Top Income Source: "
            f"{self.df[self.df['Type'] == 'Income']['Category'].value_counts().idxmax() if not self.df[self.df['Type'] == 'Income'].empty else 'N/A'}"
        )


# -------------------- Main Execution --------------------
def main():
    analyzer = TransactionAnalyzer("daily_transactions.csv")

    analyzer.summary_statistics()
    analyzer.plot_amount_distribution()
    analyzer.plot_top_categories()
    analyzer.plot_top_subcategories()
    analyzer.plot_income_vs_expense()
    analyzer.boxplot_by_category()
    analyzer.boxplot_by_subcategory()
    analyzer.boxplot_by_type()
    analyzer.monthly_trend()
    analyzer.daily_trend()
    analyzer.final_report()


if __name__ == "__main__":
    main()
