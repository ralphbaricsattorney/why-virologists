import numpy as np
import pandas as pd
import polars as pl
import shap

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import ElasticNetCV
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import confusion_matrix, roc_curve, auc

import matplotlib.pyplot as plt
import seaborn as sns


def aggregate_small_features(df: pl.DataFrame) -> pl.DataFrame:
    col_names = df.columns
    result_rows = []
    for row in df.iter_rows(named=True):
        abs_values = {col: abs(row[col]) for col in col_names}
        sorted_cols = sorted(abs_values, key=abs_values.get, reverse=True)

        top_cols = sorted_cols[:30]
        remaining_cols = sorted_cols[30:]
        top_values = {col: row[col] for col in top_cols}
        top_values["other_features"] = sum(row[col] for col in remaining_cols)

        result_rows.append(top_values)
    return pl.DataFrame(result_rows)


def plot_roc_curve(y_test, y_score):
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
    plt.savefig("oos_roc_curve.png")
    plt.close()


def plot_confusion_matrix(cm, class_labels=None, cmap="Blues"):
    """
    Plots a confusion matrix with nice formatting.

    Parameters:
        y_true: list or array, ground truth labels
        y_pred: list or array, predicted labels
        class_labels: list, optional, names of classes
        cmap: str, optional, colormap for the heatmap
    """
    if class_labels is None:
        class_labels = ["Non-Rogues", "Rogues"]

    fig, ax = plt.subplots(figsize=(6, 6))

    # Create heatmap
    sns.heatmap(cm, annot=True, fmt="d", cmap=cmap, cbar=False,
        xticklabels=class_labels, yticklabels=class_labels
    )

    # Labels and title
    ax.set_xlabel("Predicted Rogues", fontsize=12)
    ax.set_ylabel("True Rogues", fontsize=12)
    ax.set_title("Out-of-sample Confusion Matrix, 0.1 threshold", fontsize=14)

    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig("oos_cm.png")
    plt.close()


def listify(string):
    if string is None:
        return []
    return string.split(";")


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


class Preprocessor(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.works_count = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        self.cited_by_count = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        self.summary_stats_2yr_mean_citedness = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        self.summary_stats_h_index = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        self.diversified_funding = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        #self.institutions = MultiLabelBinarizerWrapper(feature_name="affiliations_display_names")
        #self.topics = MultiLabelBinarizerWrapper(feature_name="topics_subfields")
        #self.funders = MultiLabelBinarizerWrapper(feature_name="coded_funders")

        self.feature_names = [
            "works_count",
            "cited_by_count",
            "summary_stats_2yr_mean_citedness",
            "summary_stats_h_index",
            "diversified_funding"
        ]

    def fit(self, X):
        self.works_count.fit(np.array(X["works_count"]).reshape(-1, 1))
        self.cited_by_count.fit(np.array(X["cited_by_count"]).reshape(-1, 1))
        self.summary_stats_2yr_mean_citedness.fit(np.array(X["summary_stats_2yr_mean_citedness"]).reshape(-1, 1))
        self.summary_stats_h_index.fit(np.array(X["summary_stats_h_index"]).reshape(-1, 1))
        self.diversified_funding.fit(np.array(X["diversified_funding"]).reshape(-1, 1))
        #self.institutions.fit(X[self.institutions.feature_name])
        #self.topics.fit(X[self.topics.feature_name])
        #self.funders.fit(X[self.funders.feature_name])
        #self.feature_names = self.feature_names + list(self.institutions.mlb.classes_) + list(self.topics.mlb.classes_) + list(self.funders.mlb.classes_)

    def transform(self, X):
        return pd.DataFrame(
            np.concat(
                [
                    self.works_count.transform(np.array(X["works_count"]).reshape(-1, 1)),
                    self.cited_by_count.transform(np.array(X["cited_by_count"]).reshape(-1, 1)),
                    self.summary_stats_2yr_mean_citedness.transform(np.array(X["summary_stats_2yr_mean_citedness"]).reshape(-1, 1)),
                    self.summary_stats_h_index.transform(np.array(X["summary_stats_h_index"]).reshape(-1, 1)),
                    self.diversified_funding.transform(np.array(X["diversified_funding"]).reshape(-1, 1)),
                    #self.institutions.transform(X[self.institutions.feature_name]),
                    #self.topics.transform(X[self.topics.feature_name]),
                    #self.funders.transform(X[self.funders.feature_name])
                ], axis=1
            ), columns=self.feature_names
        )

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)


def do_preprocessing(data, target):
    modeling_fields = {
        "display_name": None,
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

    for idx, field in enumerate(modeling_fields.keys()):
        if modeling_fields[field] == "onehot":
            data = data.with_columns(
                pl.col(field).map_elements(lambda x: listify(x), return_dtype=pl.List(pl.Utf8))
            )

    data = data.with_columns(pl.col("coded_funders").map_elements(lambda x: len(x) > 2, return_dtype=pl.Boolean).alias(
        "diversified_funding"))
    modeling_fields["diversified_funding"] = None
    data = data.drop_nulls()
    data = data.with_columns(rba_censure=pl.col("rba_censure").cast(pl.Boolean))
    data = data.with_columns(unsound_publications=pl.col("unsound_publications").cast(pl.Boolean))
    return data


def make_shap_values(preprocessor, model, data, X, target):
    explainer = shap.LinearExplainer(model, preprocessor.transform(X))
    shap_values = explainer(preprocessor.transform(X))
    shap_data = pl.DataFrame(shap_values.data)
    shap_data.columns = preprocessor.feature_names
    shap_data = aggregate_small_features(shap_data)
    shap_columns = shap_data.columns
    shap_data = shap_data.with_columns(virologist=np.array(data["display_name"]))
    shap_data = shap_data.with_columns(predicted_rogue_probability=model.predict(preprocessor.transform(X)))
    shap_data = shap_data.with_columns(labeled_rogue=np.array(data[target]))
    shap_data = pd.DataFrame(shap_data, columns=shap_columns + ["virologist", "predicted_rogue_probability", "labeled_rogue"])
    shap_data.to_csv(f"{target}_shap_values_small.csv", index=False)
    return


def make_shap_plots(shap_values):
    return shap.plots.beeswarm(shap_values)


def main():
    data = pl.read_csv("pyalex_authors_funding.csv")
    target = "unsound_publications"

    data = do_preprocessing(data, target)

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
    list_features = []

    data = pd.DataFrame(
        data.select(num_features + list_features + [target, "display_name"]),
        columns=num_features + list_features + [target, "display_name"]
    )
    data.to_csv("test.csv", index=False)

    # Split dataset into features and target
    X = data.drop([target, "display_name"], axis=1)
    y = data[target]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)

    preprocessor = Preprocessor()
    #model = ElasticNetCV(cv=3, l1_ratio=.5)
    model = GradientBoostingClassifier(n_estimators=250)

    preprocessor.fit(X_train)
    model.fit(preprocessor.transform(X_train), y_train)

    # Predictions
    y_pred = model.predict(preprocessor.transform(X_test)) > 0.1  # Convert regression output to binary classification

    # Evaluation
    cm = confusion_matrix(list(y_test), y_pred)

    # ROC Curve
    y_score = model.predict(preprocessor.transform(X_test))

    plot_confusion_matrix(cm)
    plot_roc_curve(y_test, y_score)
    return

#shap.plots.beeswarm(shap_values)
#shap.plots.bar(shap_values.mean(0))


#tp = (y_pred * y_test) == 1
#tp = tp[tp == True]
#baddies = tp.index

#print(data.iloc[baddies])

#shap.plots.waterfall(shap_values[162])

if __name__ == "__main__":
    main()