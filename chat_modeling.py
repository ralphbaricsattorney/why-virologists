import numpy as np
import pandas as pd
import polars as pl
import shap

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import ElasticNetCV
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import confusion_matrix, roc_curve, auc

import matplotlib.pyplot as plt


class MultiLabelBinarizerWrapper(BaseEstimator, TransformerMixin):
    def __init__(self, feature_name="feature"):
        self.mlb = MultiLabelBinarizer()
        self.feature_name = feature_name
        self.feature_names_out_ = None

    def fit(self, X, y=None):
        self.mlb.fit(X)
        self.feature_names_out_ = [f"{self.feature_name}_{label}" for label in self.mlb.classes_]
        return self

    def transform(self, X):
        binarized_data = self.mlb.transform(X)
        return pd.DataFrame(binarized_data, columns=self.feature_names_out_)

    def get_feature_names_out(self):
        return self.feature_names_out_

data = pl.read_csv("pyalex_authors_funding.csv")
target = "rba_censure"

modeling_fields = {
    "works_count": None,
    "cited_by_count": None,
    "summary_stats_2yr_mean_citedness": None,
    "summary_stats_h_index": None,
    "summary_stats_i10_index": None,
    "last_known_institutions_display_names": "onehot",
    "topics_subfields": "onehot",
    "topics_fields": "onehot",
    "affiliations_display_names": "onehot",
    "coded_funders": "onehot",
    "rba_censure": None,
    "unsound_publications": None
}

data = data.select(modeling_fields.keys())

def listify(string):
    if string is None:
        return []
    return string.split(";")

for idx, field in enumerate(modeling_fields.keys()):
    if modeling_fields[field] == "onehot":
        data = data.with_columns(
            pl.col(field).map_elements(lambda x: listify(x), return_dtype=pl.List(pl.Utf8))
        )

data = data.with_columns(pl.col("coded_funders").map_elements(lambda x: len(x) > 2, return_dtype=pl.Boolean).alias("diversified_funding"))
modeling_fields["diversified_funding"] = None
data = data.drop_nulls()
data = data.with_columns(rba_censure=pl.col("rba_censure").cast(pl.Boolean))
data = data.with_columns(unsound_publications=pl.col("unsound_publications").cast(pl.Boolean))

# Define feature types
num_features = [
    "works_count",
    "cited_by_count",
    "summary_stats_2yr_mean_citedness",
    "summary_stats_h_index",
    "diversified_funding",

]
list_features = [
    "affiliations_display_names",
    "topics_subfields",
    "coded_funders"
]

data = pd.DataFrame(
    data.select(num_features + list_features + [target]),
    columns=num_features + list_features + [target]
)

# Split dataset into features and target
X = data.drop(target, axis=1)
y = data[target]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)


last_known_institutions_transformer = Pipeline([
    ("institutions", MultiLabelBinarizerWrapper(feature_name="affiliations_display_names"))
])

topics_subfields_transformer = Pipeline([
    ("topics", MultiLabelBinarizerWrapper(feature_name="topics_subfields"))
])

coded_funders_transformer = Pipeline([
    ("funders", MultiLabelBinarizerWrapper(feature_name="coded_funders"))
])

list_transformer = ColumnTransformer([
    ("institutions1", last_known_institutions_transformer, "affiliations_display_names"),
    ("topics1", topics_subfields_transformer, "topics_subfields"),
    ("funders1", coded_funders_transformer, "coded_funders")
])


# Define preprocessing steps
num_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Apply transformations
preprocessor = ColumnTransformer([
    ("num", num_transformer, num_features),
    ("list", list_transformer, list_features)
])

# Create model pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", ElasticNetCV(cv=3, l1_ratio=.5))
])


# Train model
model.fit(X_train, y_train)

print(model[0].transform(X_train).shape)

# Predictions
y_pred = model.predict(X_test) > 0.1  # Convert regression output to binary classification

# Evaluation
cm = confusion_matrix(list(y_test), y_pred)
print("Confusion Matrix:")
print(cm)

# ROC Curve
y_score = model.predict(X_test)
fpr, tpr, _ = roc_curve(list(y_test), y_score)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, color="darkorange", lw=2, label="ROC curve (area = {:.2f})".format(roc_auc))
plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Receiver Operating Characteristic")
plt.legend(loc="lower right")
plt.show()

#explainer = shap.LinearExplainer(model[-1], model[:-1].transform(X))
#shap_values = explainer(model[:-1].transform(X))