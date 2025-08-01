import pyalex
import polars as pl

pyalex.config.email = "pandemichotline@gmail.com"

from pyalex import Authors

data = pl.read_csv("data/wiki_virologists.csv")
data = data.filter(pl.col("alive") == True)
#author_names = list(data["Name"])
#data = data.select(["Name", "Notable Funding Sources"])

results = []
author_names = ["Katherine Izhikevich", "Jennifer L. Havens", "Andrew Magee", "Edyth Parker", "Moritz Kraemer", "Lorena Malpica Serrano", "Matthew B. Rogers", "Thomas P. Peacock", "Scott Hughes"]
for author_name in author_names:
#for author_name in author_names:
    authors = Authors().search_filter(display_name=author_name.split("(")[0]).get()
    if not authors:
        print(author_name.split("(")[0])
        results.append({"rba_name": author_name})
    else:
        author_results = authors[0]
        author_results.update({"rba_name": author_name})
        results.append(author_results)

results = pl.DataFrame(results)


def dedupe(semicolon_field):
    return ";".join(sorted(list(set(semicolon_field.split(";")))))


def process_summary_stats(df):
    df = df.with_columns(
        df["summary_stats"]
        .struct.field("2yr_mean_citedness")
        .alias("summary_stats_2yr_mean_citedness"),
        df["summary_stats"].struct.field("h_index").alias("summary_stats_h_index"),
        df["summary_stats"].struct.field("i10_index").alias("summary_stats_i10_index"),
    )
    df = df.drop(["summary_stats"])
    return df


def process_affiliations(df: pl.DataFrame) -> pl.DataFrame:
    df = df.with_columns(
        df["affiliations"]
        .list.eval(
            pl.element().struct.field("institution").struct.field("display_name")
        )
        .list.join(";")
        .alias("affiliations_display_names")
    )
    df = df.drop(["affiliations"])
    df = df.with_columns(
        pl.col("affiliations_display_names")
        .map_elements(lambda x: dedupe(x), return_dtype=pl.Utf8)
        .alias("affiliations_display_names")
    )
    return df


def process_last_known_institutions(df: pl.DataFrame) -> pl.DataFrame:
    df = df.with_columns(
        df["last_known_institutions"]
        .list.eval(pl.element().struct.field("display_name"))
        .list.join(";")
        .alias("last_known_institutions_display_names")
    )
    df = df.drop("last_known_institutions")
    df = df.with_columns(
        pl.col("last_known_institutions_display_names")
        .map_elements(lambda x: dedupe(x), return_dtype=pl.Utf8)
        .alias("last_known_institutions_display_names")
    )
    return df


def process_topics(df: pl.DataFrame) -> pl.DataFrame:
    df = df.with_columns(
        df["topics"]
        .list.eval(pl.element().struct.field("display_name"))
        .list.join(";")
        .alias("topics_display_names"),
        df["topics"]
        .list.eval(pl.element().struct.field("subfield").struct.field("display_name"))
        .list.join(";")
        .alias("topics_subfields"),
        df["topics"]
        .list.eval(pl.element().struct.field("field").struct.field("display_name"))
        .list.join(";")
        .alias("topics_fields"),
    )
    df = df.drop(["topics"])
    df = df.with_columns(
        pl.col("topics_display_names")
        .map_elements(lambda x: dedupe(x), return_dtype=pl.Utf8)
        .alias("topics_display_names")
    )
    df = df.with_columns(
        pl.col("topics_fields")
        .map_elements(lambda x: dedupe(x), return_dtype=pl.Utf8)
        .alias("topics_fields")
    )
    df = df.with_columns(
        pl.col("topics_subfields")
        .map_elements(lambda x: dedupe(x), return_dtype=pl.Utf8)
        .alias("topics_subfields")
    )
    return df


results = results.drop(
    [
        "display_name_alternatives",
        "ids",
        "x_concepts",
        "relevance_score",
        "counts_by_year",
        "topic_share",
    ]
)
results = process_affiliations(
    process_topics(process_last_known_institutions(process_summary_stats(results)))
)
#results = results.join(data, how="left", left_on="rba_name", right_on="Name")
results.sort(by="rba_name").write_csv("secondary_pyalex_authors.csv")
