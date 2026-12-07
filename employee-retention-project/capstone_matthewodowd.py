"""
ISM2411 Capstone — Employee Retention Analysis
Author: Matthew O'Dowd
Date: December 6, 2026

Business Questions:
  1. Which departments and job levels lose the most people?
  2. Do people who get more training stay?
  3. Does working remotely change who leaves?

AI Disclosure: ChatGPT was used to assist with data inspection,
data cleaning, visualization support, pandas syntax, matplotlib syntax, and error debugging
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ── 1. LOAD ───────────────────────────────────────────────────

# Use the script's location so the code runs from any directory.
PROJECT_DIR = Path(__file__).resolve().parent
DATA_FILE = PROJECT_DIR / "data" / "capstone_hr.csv"
CHART_DIR = PROJECT_DIR / "charts"

df = pd.read_csv(DATA_FILE)

print("Raw shape:", df.shape)
print("\nFirst five rows:")
print(df.head())

print("\nDataset information:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())

print("\nDescriptive statistics:")
print(df.describe(include="all"))

print("\nDuplicate rows:")
print(df.duplicated().sum())

print("\nCategorical values:")
for column in ["Department", "Job Level", "Location", "Left Company"]:
    print("\n" + column + ":")
    print(df[column].value_counts(dropna=False))
# initial data inspection and cleaning steps
#
# 1. The raw dataset contains 5,000 rows and 10 columns.
# 2. There are 40 duplicate records that could inflate employee counts.
# 3. Hire Date contains 25 missing values and additional invalid dates.
# 4. Location contains 107 missing values.
# 5. Performance Rating contains 402 missing values.
# 6. Annual Salary and Last Raise are stored as text with dollar
#    signs and commas instead of numeric values.
# 7. Last Raise contains 130 negative amounts that require review.
# 8. Department contains inconsistent capitalization, extra spaces,
#    and spelling errors such as "Customer Suport" and "engneering".
# 9. Three records contain 9,999 training hours, an apparent
#    placeholder value rather than a realistic number of hours.
# 10. Hire Date needs to be converted to a datetime data type.
# 11. Left Company contains Yes and No values that can be converted
#     into a numerical indicator to calculate employee turnover rates.


# ── 2. CLEAN ──────────────────────────────────────────────────

# Standardize column names to make them consistent and easier to reference.
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Remove duplicate records to prevent employees from being counted twice.
df = df.drop_duplicates().copy()

# Convert hire dates to datetime using mixed formats.
# Invalid dates become NaT, but employee records are retained for turnover analysis.
df["hire_date"] = pd.to_datetime(
    df["hire_date"], format="mixed", errors="coerce"
)

# Convert annual salary and last raise to numeric values
# so compensation can be accurately summarized and compared.
for column in ["annual_salary", "last_raise"]:
    df[column] = df[column].str.replace("$", "", regex=False)
    df[column] = df[column].str.replace(",", "", regex=False)
    df[column] = pd.to_numeric(df[column], errors="coerce")

# Treat negative raises as missing because it is unclear whether
# they represent data entry errors or actual pay reductions.
df.loc[df["last_raise"] < 0, "last_raise"] = float("nan")

# Replace the 9999 training-hour placeholder with a missing value
# to prevent unrealistic values from distorting training analysis.
df.loc[df["training_hours"] == 9999, "training_hours"] = float("nan")

# Label missing locations as Unknown to retain employees without
# incorrectly classifying them as remote or office-based workers.
df["location"] = df["location"].fillna("Unknown")

# Preserve missing performance ratings because assigning an estimated
# rating could misrepresent an employee's actual performance.

# Standardize department names to prevent the same department
# from being counted as multiple separate groups.
df["department"] = df["department"].str.strip().str.title()

# Correct observed department spelling errors to ensure accurate grouping.
df["department"] = df["department"].replace({
    "Customer Suport": "Customer Support",
    "Engneering": "Engineering"
})

# Verify the results of the cleaning process.
print("\nClean shape:", df.shape)

print("\nMissing values after cleaning:")
print(df.isnull().sum())

print("\nDuplicate rows after cleaning:")
print(df.duplicated().sum())

print("\nCleaned department categories:")
print(df["department"].value_counts())

print("\nCleaned location categories:")
print(df["location"].value_counts())

print("\nCleaned descriptive statistics:")
print(df.describe())
# Verify that employee IDs are unique to prevent double-counting.
print("\nDuplicate employee IDs:")
print(df["employee_id"].duplicated().sum())

# Verify job level categories for department and job level analysis.
print("\nCleaned job level categories:")
print(df["job_level"].value_counts())

# Verify employee departure categories for accurate turnover calculations.
print("\nEmployee departure categories:")
print(df["left_company"].value_counts())

# Check salary ranges for any remaining impossible monetary values.
print("\nCompensation statistics:")
print(df[["annual_salary", "last_raise"]].describe())


# ── 3. DERIVED COLUMNS ────────────────────────────────────────

# Convert Yes and No into numerical values to calculate departure rates.
df["left_company_flag"] = df["left_company"].map({"Yes": 1, "No": 0})

# Group training hours to compare departure rates across training levels.
df["training_group"] = pd.cut(
    df["training_hours"],
    bins=[-1, 10, 30, 120],
    labels=["Low", "Moderate", "High"]
)

# Classify employee locations to compare remote and on-site workers.
df["work_arrangement"] = df["location"].map({
    "Tampa": "On-site",
    "Orlando": "On-site",
    "Miami": "On-site",
    "Remote": "Remote",
    "Unknown": "Unknown"
})

# Verify that the new columns were created successfully.
print("\nShape after adding derived columns:", df.shape)

print("\nDerived columns:")
print(df[["left_company_flag", "training_group", "work_arrangement"]].head())

print("\nTraining groups:")
print(df["training_group"].value_counts(dropna=False))

print("\nWork arrangements:")
print(df["work_arrangement"].value_counts())


# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────

print("\nDescriptive statistics (clean):")
print(df.describe())

# Calculate company-wide employee statistics to establish
# a benchmark for comparing employee groups.
total_employees = len(df)
employees_left = df["left_company_flag"].sum()
employees_stayed = total_employees - employees_left

departure_rate = df["left_company_flag"].mean() * 100
retention_rate = 100 - departure_rate

print("\nCompany-wide employee summary:")
print(f"Total employees: {total_employees:,}")
print(f"Employees who left: {employees_left:,}")
print(f"Employees who stayed: {employees_stayed:,}")
print(f"Departure rate: {departure_rate:.2f}%")
print(f"Retention rate: {retention_rate:.2f}%")

# Summarize compensation and training to understand
# the overall characteristics of the workforce.
average_salary = df["annual_salary"].mean()
average_training = df["training_hours"].mean()

print(f"\nAverage annual salary: ${average_salary:,.2f}")
print(f"Average training hours: {average_training:.2f}")

# Summarize workforce distribution to provide context
# for comparisons between employee groups.
print("\nEmployees by department:")
print(df["department"].value_counts())

print("\nEmployees by job level:")
print(df["job_level"].value_counts())

print("\nEmployees by work arrangement:")
print(df["work_arrangement"].value_counts())


# ── 5. BUSINESS QUESTION 1 ────────────────────────
# Which departments and job levels lose the most people?

# Calculate employee departures and departure rates by department.
department_summary = df.groupby("department").agg(
    total_employees=("employee_id", "count"),
    employees_left=("left_company_flag", "sum"),
    departure_rate=("left_company_flag", "mean")
)

department_summary["departure_rate"] *= 100

department_summary = department_summary.sort_values(
    "departure_rate", ascending=False
)

print("\nBusiness Question 1:")
print("\nEmployee departures by department:")
print(department_summary.round(2))

# Calculate employee departures and departure rates by job level.
job_level_summary = df.groupby("job_level").agg(
    total_employees=("employee_id", "count"),
    employees_left=("left_company_flag", "sum"),
    departure_rate=("left_company_flag", "mean")
)

job_level_summary["departure_rate"] *= 100

job_level_summary = job_level_summary.sort_values(
    "departure_rate", ascending=False
)

print("\nEmployee departures by job level:")
print(job_level_summary.round(2))

# Calculate departure rates for each department and job level combination.
department_level_rates = df.pivot_table(
    index="department",
    columns="job_level",
    values="left_company_flag",
    aggfunc="mean"
) * 100

# Arrange job levels in order of seniority.
department_level_rates = department_level_rates[
    ["Entry", "Associate", "Senior", "Manager", "Director"]
]

print("\nDeparture rates by department and job level (%):")
print(department_level_rates.round(2))

# Create the charts folder if it does not already exist.
CHART_DIR.mkdir(parents=True, exist_ok=True)

# Create a heatmap to highlight groups with higher departure rates.
plt.figure(figsize=(11, 6))

sns.heatmap(
    department_level_rates,
    annot=True,
    fmt=".1f",
    cmap="YlOrRd",
    linewidths=0.5,
    cbar_kws={"label": "Departure Rate (%)"}
)

plt.title("Employee Departure Rates by Department and Job Level")
plt.xlabel("Job Level")
plt.ylabel("Department")
plt.tight_layout()

# Save the chart for the GitHub repository and written report.
plt.savefig(
    CHART_DIR / "department_job_level_departures.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()
print("\nEmployee counts by department and job level:")
print(pd.crosstab(df["department"], df["job_level"]))
# Finding: Customer Support accounts for 41.44% of all employee
# departures despite representing only 23.37% of the workforce.
# Its departure rate of 41.33% exceeds the company-wide rate
# of 23.31%. Entry-level employees also have the highest overall
# departure rate of any job level at 30.39%.
# Within Customer Support, 196 of 378 entry-level employees
# left the company, representing a departure rate of 51.85%.

# Business recommendation: Prioritize retention initiatives within
# Customer Support, particularly for entry-level employees, and
# investigate whether onboarding, workload, or management practices
# contribute to the elevated departure rate.


# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Do people who get more training stay?

# Exclude employees with missing training hours because their
# training levels cannot be accurately classified.
training_data = df.dropna(subset=["training_group"])

# Calculate departure and retention statistics by training group.
training_summary = training_data.groupby(
    "training_group", observed=True
).agg(
    total_employees=("employee_id", "count"),
    employees_left=("left_company_flag", "sum"),
    departure_rate=("left_company_flag", "mean")
)

training_summary["departure_rate"] *= 100

training_summary["employees_stayed"] = (
    training_summary["total_employees"]
    - training_summary["employees_left"]
)

training_summary["retention_rate"] = (
    100 - training_summary["departure_rate"]
)

print("\nBusiness Question 2:")
print("\nEmployee retention by training group:")
print(training_summary.round(2).to_string())

# Compare average training hours between employees who
# stayed and employees who left the company.
print("\nAverage training hours by departure status:")
print(df.groupby("left_company")["training_hours"].mean().round(2))

# Create a bar chart comparing departure rates by training group.
plt.figure(figsize=(9, 6))

bars = plt.bar(
    training_summary.index,
    training_summary["departure_rate"],
    color=["#C65D32", "#E0B04B", "#4682B4"],
    edgecolor="black"
)

# Display the exact departure rate above each bar.
plt.bar_label(bars, fmt="%.1f%%", padding=4)

# Include the company-wide departure rate as a benchmark.
plt.axhline(
    departure_rate,
    color="black",
    linestyle="--",
    label=f"Company-wide rate ({departure_rate:.2f}%)"
)

plt.title("Employee Departure Rates by Training Level")
plt.xlabel("Training Level (Hours)")
plt.ylabel("Departure Rate (%)")
plt.xticks(
    [0, 1, 2],
    ["Low (0-10)", "Moderate (11-30)", "High (31-120)"]
)
plt.ylim(0, max(training_summary["departure_rate"].max(),
                departure_rate) + 10)
plt.legend()
plt.tight_layout()

# Save the chart for the GitHub repository and written report.
plt.savefig(
    CHART_DIR / "training_departure_rates.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()
# Finding: Employees with low training hours had a departure
# rate of 31.48%, compared to 19.80% for moderate training
# and 14.33% for high training. Employees in the low training
# group had roughly 2.2 times the departure rate of
# employees in the high training group.
# Employees who stayed received an average of 23.27 training
# hours, compared to 15.48 hours for employees who left.

# Business recommendation: Expand access to employee training
# and professional development, particularly for employees
# receiving 10 or fewer training hours. Monitor departure rates
# following implementation to evaluate whether additional
# training improves employee retention.


# ── 7. BUSINESS QUESTION 3 ──────────────────────────────
# Does working remotely change who leaves?

# Exclude unknown work arrangements to avoid incorrectly
# classifying employees as remote or on-site.
work_data = df[df["work_arrangement"].isin(["On-site", "Remote"])]

# Calculate departure and retention statistics by work arrangement.
work_summary = work_data.groupby("work_arrangement").agg(
    total_employees=("employee_id", "count"),
    employees_left=("left_company_flag", "sum"),
    departure_rate=("left_company_flag", "mean")
)

work_summary["departure_rate"] *= 100

work_summary["employees_stayed"] = (
    work_summary["total_employees"]
    - work_summary["employees_left"]
)

work_summary["retention_rate"] = (
    100 - work_summary["departure_rate"]
)

print("\nBusiness Question 3:")
print("\nEmployee retention by work arrangement:")
print(work_summary.round(2).to_string())

# Compare work arrangements within each department to determine
# whether the relationship varies across different business areas.
work_department_rates = work_data.pivot_table(
    index="department",
    columns="work_arrangement",
    values="left_company_flag",
    aggfunc="mean"
) * 100

print("\nDeparture rates by department and work arrangement (%):")
print(work_department_rates.round(2))

# Check employee counts to provide context for departmental rates.
print("\nEmployee counts by department and work arrangement:")
print(pd.crosstab(
    work_data["department"],
    work_data["work_arrangement"]
))

# Create a bar chart comparing remote and on-site departure rates.
plt.figure(figsize=(8, 6))

bars = plt.bar(
    work_summary.index,
    work_summary["departure_rate"],
    color=["#4682B4", "#2E8B57"],
    edgecolor="black",
    width=0.5
)

# Display the departure percentage above each bar.
plt.bar_label(bars, fmt="%.1f%%", padding=4)

# Include the company-wide departure rate for comparison.
plt.axhline(
    departure_rate,
    color="black",
    linestyle="--",
    label=f"Company-wide rate ({departure_rate:.2f}%)"
)

plt.title("Employee Departure Rates by Work Arrangement")
plt.xlabel("Work Arrangement")
plt.ylabel("Departure Rate (%)")
plt.ylim(0, max(work_summary["departure_rate"].max(),
                departure_rate) + 10)
plt.legend()
plt.tight_layout()

# Save the chart for the GitHub repository and written report.
plt.savefig(
    CHART_DIR / "remote_onsite_departure_rates.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()
# Finding: Remote employees had a departure rate of 17.85%,
# compared to 25.08% for on-site employees, a difference of
# 7.23 percentage points. Remote employees had lower departure
# rates across all seven departments.
# Customer Support had the largest difference, with an on-site
# departure rate of 44.59% compared to 32.01% for remote employees.

# Business recommendation: Consider expanding flexible and remote
# work opportunities, particularly within Customer Support.
# Implement a pilot program and monitor employee departure rates
# to evaluate whether increased workplace flexibility improves
# employee retention.

# ── 8. SAVE CLEAN DATA ─────────────────────────────────────────

# Save the cleaned dataset separately to preserve the original
# raw data and make the processed data available for future analysis.
CLEAN_DATA_FILE = PROJECT_DIR / "data" / "clean_data.csv"

df.to_csv(CLEAN_DATA_FILE, index=False)