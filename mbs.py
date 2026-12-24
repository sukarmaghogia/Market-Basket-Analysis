import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

my_retail_data = pd.read_excel("retail_data.xlsx")
print(my_retail_data.head())

my_retail_data["Description"] = my_retail_data["Description"].str.strip()
my_retail_data.dropna(axis=0, subset=["InvoiceNo"], inplace=True)
my_retail_data["InvoiceNo"] = my_retail_data["InvoiceNo"].astype("str")
my_retail_data = my_retail_data[~my_retail_data["InvoiceNo"].str.contains("C", na=False)]

print(my_retail_data["Country"].value_counts())
my_basket = (
my_retail_data[my_retail_data["Country"] == "Germany"]
.groupby(["InvoiceNo", "Description"])["Quantity"]
.sum()
.unstack()
.reset_index()
.fillna(0)
.set_index("InvoiceNo")
)

def encode_units(x):
    if x <= 0:
      return 0
    if x >= 1:
      return 1

my_basket_sets = my_basket.map(encode_units)
if "POSTAGE" in my_basket_sets.columns:
  my_basket_sets.drop("POSTAGE", inplace=True, axis=1)

frequent_itemsets = apriori(my_basket_sets, min_support=0.07, use_colnames=True)
rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1)
print(rules.head())

filtered_rules = rules[(rules["lift"] >= 3) & (rules["confidence"] >= 0.3)]
print(filtered_rules)