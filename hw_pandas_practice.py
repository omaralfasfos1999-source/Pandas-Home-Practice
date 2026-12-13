# hw_pandas_practice.py
# Take-Home Practice Worksheet: Mastering Pandas Methods
# Course: Artificial Intelligence Programming and Tools (1505223)
import math
from io import StringIO
import numpy as np
import pandas as pd

# SECTION 1 | Series Foundations, Index Rules & Label Alignment
s_a = pd.Series({"Math": 85, "AI": 92, "DB": 78})
s_b = pd.Series({"AI": 5, "OS": 4, "Math": 3}, index=["AI", "OS", "Math", "Web"])
# 1.1
s_a.name = "midterm"
s_a.index.name = "course"
print("\n1.1 - Series, index, and NumPy array")
print(s_a)
print(s_a.index)
print(s_a.to_numpy())
print("s_a.loc['AI']:", s_a.loc["AI"])
print("s_a.iloc[0]:", s_a.iloc[0])
# 1.2
print("\n1.2 - Index immutability")
try:
    s_a.index[0] = "Physics"
except TypeError as error:
    print(error)
# 1.3
print("\n1.3 - Membership")
print('"AI" in s_a:', "AI" in s_a)
print("92 in s_a:", 92 in s_a)
# "AI" is True because Series membership checks index labels; 92 is False because it checks the index, not values.
# 1.4
print("\n1.4 - Missing values and aligned addition")
print("s_b.isna():", s_b.isna().to_list())
print("s_b.notna():", s_b.notna().to_list())
print("s_a + s_b:")
print(s_a + s_b)
print("s_a.add(s_b, fill_value=0):")
print(s_a.add(s_b, fill_value=0))
# "Web" remains NaN because it is missing in both aligned Series; fill_value cannot fill both sides.
# 1.5
print("\n1.5 - Square root, rounding, dictionary, and duplicate labels")
print(np.sqrt(s_a).round(2).to_dict())
d = pd.Series([10, 20, 30], index=["x", "x", "y"])
print("Is the index unique?", d.index.is_unique)

# SECTION 2 | DataFrame Construction, Transpose & Safe Updating
enrollment = {"CS": {2024: 180, 2025: 195, 2026: 210}, "AI": {2025: 140, 2026: 185}}
# 2.1
df_e = pd.DataFrame(enrollment)
df_e.index.name = "year"
df_e.columns.name = "major"
print("\n2.1 - DataFrame construction")
print(df_e)
print("Shape:", df_e.shape)
print("Columns:", df_e.columns)
print("First rows with head():")
print(df_e.head())
print("Transpose:")
print(df_e.T)
print("NumPy array:")
print(df_e.to_numpy())
# 2.2
print("\n2.2 - Scalar access and row slicing")
print("df_e.at[2026, 'AI']:", df_e.at[2026, "AI"])
print("df_e.iat[0, 0]:", df_e.iat[0, 0])
print("df_e.iloc[0, 1]:", df_e.iloc[0, 1])
print("df_e[:2] (first two ROWS):")
print(df_e[:2])
# df_e[:2] slices rows, not columns.
# 2.3
print("\n2.3 - Safe updating and snapshot behavior")
df_e["total"] = df_e["CS"] + df_e["AI"]
df_e.loc[2024, "AI"] = 110
print(df_e)
# total does not recalculate automatically; it is a snapshot of the earlier calculation.
del df_e["total"]
print("After deleting 'total':")
print(df_e)
# 2.4
print("\n2.4 - Random DataFrame, transpose, and replacement")
rng = np.random.default_rng(7)
random_df = pd.DataFrame(rng.integers(1, 51, size=(4, 4)), index=["r1", "r2", "r3", "r4"], columns=["c1", "c2", "c3", "c4"])
print("Original random DataFrame:")
print(random_df)
transposed_df = random_df.T
transposed_df[transposed_df < 20] = 0
print("Transposed DataFrame with entries below 20 replaced by 0:")
print(transposed_df)

# SECTION 3 | Drop, Reindex, Sorting, Ranking & Function Application
df3 = pd.DataFrame({"dept": ["CS", "AI", "CS", "AI"], "score": [88, 95, 72, 88]}, index=["e1", "e2", "e3", "e4"])
num_df = pd.DataFrame({"a": [4, 9, 16], "b": [25, 36, 49]})
# 3.1
print("\n3.1 - Drop and non-destructive proof")
print("Drop row e3:")
print(df3.drop(index=["e3"]))
print("Drop column dept:")
print(df3.drop("dept", axis=1))
print("Original df3 shape:", df3.shape)
# 3.2
print("\n3.2 - Reindex")
print(df3.reindex(["e1", "e5", "e4"], fill_value=0))
s_color = pd.Series(["green", "gold"], index=[0, 2])
print(s_color.reindex(range(4), method="ffill").to_list())
# 3.3
print("\n3.3 - Sort and rank")
print("Sorted by dept and score:")
print(df3.sort_values(["dept", "score"]))
print("Columns sorted alphabetically:")
print(df3.sort_index(axis="columns"))
print("Descending rank (default average ties):")
print(df3["score"].rank(ascending=False))
print("Descending rank (method='first'):")
print(df3["score"].rank(method="first", ascending=False))
# 3.4
print("\n3.4 - Apply vs. map")
def col_range(col):
    return col.max() - col.min()
print("Range by columns:")
print(num_df.apply(col_range))
print("Range by rows:")
print(num_df.apply(col_range, axis=1))
mapped = num_df.map(lambda value: math.sqrt(value))
print("Square-root mapped DataFrame:")
print(mapped)
print("Formatted to one decimal place:")
print(num_df.map(lambda value: f"{value:.1f}"))
print("mapped.equals(np.sqrt(num_df)):", mapped.equals(np.sqrt(num_df)))

# SECTION 4 | DataFrame Arithmetic, Broadcasting & Statistics
f4 = pd.DataFrame(np.arange(1, 7).reshape(3, 2), index=["r1", "r2", "r3"], columns=["c1", "c2"])
s_std = pd.Series([12.0, 18.0, 24.0, 30.0])
# 4.1
print("\n4.1 - Broadcasting")
print("f4 - f4.iloc[0] (column-aligned row broadcast):")
print(f4 - f4.iloc[0])
print("f4.sub(f4['c1'], axis='index') (row-aligned column broadcast):")
print(f4.sub(f4["c1"], axis="index"))
# axis="index" aligns Series values with row labels and broadcasts across each row.
# 4.2
print("\n4.2 - DataFrame arithmetic with different columns")
df1 = pd.DataFrame([[1, 2, 3], [4, 5, 6]], columns=["a", "b", "c"])
df2 = pd.DataFrame([[10, 20, 30, 40], [50, 60, 70, 80]], columns=["a", "b", "c", "d"])
print("df1 + df2:")
print(df1 + df2)
print("df1.add(df2, fill_value=0):")
print(df1.add(df2, fill_value=0))
# 4.3
print("\n4.3 - Descriptive statistics")
print("Column sums:")
print(f4.sum())
print("Row means:")
print(f4.mean(axis="columns"))
print("Index labels of column maxima:")
print(f4.idxmax().to_dict())
print("Describe:")
print(f4.describe())
# 4.4
print("\n4.4 - Sample and population standard deviation")
print("Sample standard deviation (ddof=1):", round(s_std.std(), 2))
print("Population standard deviation (ddof=0):", round(s_std.std(ddof=0), 2))

# SECTION 5 | CSV Parsing, Correlation & Categorical Exploration
csv5 = """day,temp,sales,promo
Mon,22,120,yes
Tue,25,150,no
Wed,28,180,yes
Thu,30,200,yes
Fri,24,140,no
"""
# 5.1
df5 = pd.read_csv(StringIO(csv5))
print("\n5.1 - Read CSV")
print(df5)
# 5.2
print("\n5.2 - Correlation, covariance, and cumulative totals")
print("(a) Correlation matrix:")
print(df5[["temp", "sales"]].corr().round(2))
print("(b) Correlation with temp:")
print(df5[["temp", "sales"]].corrwith(df5["temp"]).round(2).to_dict())
print("(c) Temperature-sales covariance:")
print(round(df5["temp"].cov(df5["sales"]), 2))
print("(d) Final cumulative totals:")
print(df5[["temp", "sales"]].cumsum().iloc[-1].to_dict())
# 5.3
print("\n5.3 - Categorical exploration")
print("Unique promo values:", df5["promo"].unique().tolist())
print("Promo value counts:", df5["promo"].value_counts().to_dict())
# 5.4
print("\n5.4 - Filter Monday and Friday")
monday_friday = df5[df5["day"].isin(["Mon", "Fri"])]
print(monday_friday["sales"].to_list())

# SECTION 6 | Mini-Project: Cleaning a Messy Weather Sensor Dataset
nan = np.nan
raw6 = pd.DataFrame({"temp": [20.0, nan, nan, 26.0, nan], "humid": [55.0, 60.0, nan, 50.0, nan], "wind": [10.0, nan, nan, -999.0, nan], "notes": [nan, nan, nan, nan, nan]}, index=["d1", "d2", "d3", "d4", "d5"])
# 6.1
print("\n6.1 - Handle documented sentinel")
cleaned6 = raw6.copy()
cleaned6.loc[cleaned6["wind"] == -999.0, "wind"] = np.nan
print(cleaned6)
# 6.2
print("\n6.2 - Drop empty column and count missing values")
cleaned6 = cleaned6.dropna(axis="columns", how="all")
print("Columns:", cleaned6.columns.to_list())
print("Missing-value counts:", cleaned6.isna().sum().to_dict())
print("Non-missing-value counts:", cleaned6.notna().sum().to_dict())
# 6.3
print("\n6.3 - Compare row-dropping rules")
print("dropna():", cleaned6.dropna().index.to_list())
print("dropna(how='all'):", cleaned6.dropna(how="all").index.to_list())
print("dropna(thresh=2):", cleaned6.dropna(thresh=2).index.to_list())
# 6.4
print("\n6.4 - Compare imputation strategies")
print("Forward fill:")
print(cleaned6.ffill())
print("Per-column dictionary fill:")
print(cleaned6.fillna({"temp": cleaned6["temp"].mean(), "humid": 55.0, "wind": 0.0}))
# 6.5 (Reflection Question — Python comment)
# Mean imputation preserves the dataset's average temperature more appropriately.
# Filling missing temperatures with 0 invents readings that do not represent actual weather,
# changing the mean and making the result scientifically misleading.
print("6.5 - Mean after mean imputation:", cleaned6["temp"].fillna(cleaned6["temp"].mean()).mean())
print("6.5 - Mean after zero imputation:", cleaned6["temp"].fillna(0).mean())
print("\nAll six worksheet sections have finished.")
