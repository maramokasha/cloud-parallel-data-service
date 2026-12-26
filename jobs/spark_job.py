import json
import sys
import time
import math

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import (
    MulticlassClassificationEvaluator,
    RegressionEvaluator,
)
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.regression import RandomForestRegressor

input_uri, output_uri = sys.argv[1], sys.argv[2]
operation = sys.argv[3]
k = int(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] else 3
target_column = sys.argv[5] if len(sys.argv) > 5 else ""
group_column = sys.argv[6] if len(sys.argv) > 6 else ""

spark = (
    SparkSession.builder
    .appName(f"CloudParallelDataService-{operation}")
    .getOrCreate()
)
started = time.time()


def write_json(payload, path):
    spark.sparkContext.parallelize([json.dumps(payload, default=str)], 1).saveAsTextFile(path)


def numeric_columns(frame):
    allowed = {"int", "bigint", "double", "float", "smallint", "tinyint", "decimal", "long", "short"}
    return [
        field.name for field in frame.schema.fields
        if field.dataType.simpleString().split("(")[0] in allowed
    ]


def run_profile(frame):
    row_count = frame.count()
    cols = frame.columns
    missing_exprs = [
        F.sum(F.when(F.col(c).isNull() | (F.trim(F.col(c).cast("string")) == ""), 1).otherwise(0)).alias(c)
        for c in cols
    ]
    missing_row = frame.agg(*missing_exprs).first().asDict() if cols else {}
    distinct = {c: frame.select(c).distinct().count() for c in cols}
    numeric = numeric_columns(frame)
    numeric_stats = {}
    if numeric:
        stats = frame.select([
            F.min(c).alias(f"{c}__min") for c in numeric
        ] + [
            F.max(c).alias(f"{c}__max") for c in numeric
        ] + [
            F.avg(c).alias(f"{c}__mean") for c in numeric
        ]).first().asDict()
        for c in numeric:
            numeric_stats[c] = {
                "min": stats.get(f"{c}__min"),
                "max": stats.get(f"{c}__max"),
                "mean": stats.get(f"{c}__mean"),
                "median": frame.approxQuantile(c, [0.5], 0.01)[0] if row_count else None,
            }
    summary = {
        "operation": "profile",
        "rows": row_count,
        "columns": len(cols),
        "column_names": cols,
        "column_types": {f.name: f.dataType.simpleString() for f in frame.schema.fields},
        "missing_values": missing_row,
        "missing_percentages": {
            c: round((missing_row.get(c, 0) / row_count) * 100, 3) if row_count else 0
            for c in cols
        },
        "distinct_values": distinct,
        "numeric_statistics": numeric_stats,
        "duplicate_rows": row_count - frame.dropDuplicates().count(),
    }
    write_json(summary, output_uri + "profile_summary")
    frame.describe().coalesce(1).write.mode("overwrite").option("header", True).csv(output_uri + "describe_csv")


def run_clean(frame):
    before = frame.count()
    no_duplicates = frame.dropDuplicates()
    removed_duplicates = before - no_duplicates.count()
    result = no_duplicates
    numeric = numeric_columns(result)
    for c in numeric:
        mean_value = result.select(F.avg(c)).first()[0]
        result = result.fillna({c: float(mean_value) if mean_value is not None else 0.0})
    non_numeric = [c for c in result.columns if c not in numeric]
    if non_numeric:
        result = result.fillna({c: "Unknown" for c in non_numeric})
    after = result.count()
    result.write.mode("overwrite").parquet(output_uri + "cleaned_data")
    write_json({
        "operation": "clean",
        "rows_before": before,
        "rows_after": after,
        "duplicates_removed": removed_duplicates,
        "missing_values_strategy": "numeric columns: mean imputation; non-numeric columns: 'Unknown'",
    }, output_uri + "cleaning_summary")


def run_kmeans(frame):
    numeric = numeric_columns(frame)
    if len(numeric) < 2:
        raise ValueError("K-Means requires at least two numeric feature columns.")
    usable = frame.select(*numeric).na.drop()
    if usable.count() < k:
        raise ValueError(f"K-Means requires at least K={k} complete rows.")
    assembler = VectorAssembler(inputCols=numeric, outputCol="features", handleInvalid="skip")
    vectors = assembler.transform(usable)
    model = KMeans(k=k, seed=42, featuresCol="features", predictionCol="prediction").fit(vectors)
    model.transform(vectors).drop("features").write.mode("overwrite").parquet(output_uri + "clusters")
    write_json({
        "operation": "kmeans",
        "k": k,
        "numeric_columns": numeric,
        "cluster_centers": [
            {"cluster": i, "center": [float(x) for x in center]}
            for i, center in enumerate(model.clusterCenters())
        ],
        "training_rows": usable.count(),
        "cost": float(model.summary.trainingCost) if hasattr(model, "summary") else None,
    }, output_uri + "kmeans_summary")


def feature_columns(frame, target):
    return [c for c in numeric_columns(frame) if c != target]


def run_classification(frame):
    if target_column not in frame.columns:
        raise ValueError(f"Target column '{target_column}' was not found.")
    features = feature_columns(frame, target_column)
    if not features:
        raise ValueError("Classification requires at least one numeric feature column besides the target.")
    usable = frame.select(*features, target_column).dropna()
    if usable.select(target_column).distinct().count() < 2:
        raise ValueError("Classification target must contain at least two classes.")
    label_indexer = StringIndexer(inputCol=target_column, outputCol="label", handleInvalid="skip")
    assembler = VectorAssembler(inputCols=features, outputCol="features", handleInvalid="skip")
    train, test = usable.randomSplit([0.8, 0.2], seed=42)
    if train.count() == 0 or test.count() == 0:
        raise ValueError("Not enough records for a train/test split; use a larger dataset.")
    classifier = RandomForestClassifier(
        featuresCol="features", labelCol="label", predictionCol="prediction",
        numTrees=30, seed=42
    )
    pipeline = Pipeline(stages=[label_indexer, assembler, classifier])
    model = pipeline.fit(train)
    predictions = model.transform(test)
    evaluator = MulticlassClassificationEvaluator(
        labelCol="label", predictionCol="prediction", metricName="accuracy"
    )
    accuracy = evaluator.evaluate(predictions)
    predictions.select(target_column, "label", "prediction", "probability").write.mode("overwrite").parquet(
        output_uri + "classification_predictions"
    )
    write_json({
        "operation": "classification",
        "target_column": target_column,
        "feature_columns": features,
        "algorithm": "RandomForestClassifier",
        "accuracy": float(accuracy),
        "train_rows": train.count(),
        "test_rows": test.count(),
    }, output_uri + "classification_summary")


def run_regression(frame):
    if target_column not in frame.columns:
        raise ValueError(f"Target column '{target_column}' was not found.")
    features = feature_columns(frame, target_column)
    if not features:
        raise ValueError("Regression requires at least one numeric feature column besides the target.")
    usable = frame.select(*features, target_column).dropna()
    usable = usable.withColumn(target_column, F.col(target_column).cast("double")).dropna()
    if usable.count() < 5:
        raise ValueError("Regression requires at least five complete numeric-target records.")
    assembler = VectorAssembler(inputCols=features, outputCol="features", handleInvalid="skip")
    train, test = usable.randomSplit([0.8, 0.2], seed=42)
    if train.count() == 0 or test.count() == 0:
        raise ValueError("Not enough records for a train/test split; use a larger dataset.")
    regressor = RandomForestRegressor(
        featuresCol="features", labelCol=target_column, predictionCol="prediction",
        numTrees=30, seed=42
    )
    
    pipeline = Pipeline(stages=[assembler, regressor])
    model = pipeline.fit(train)
    predictions = model.transform(test)

    rmse = RegressionEvaluator(
        labelCol=target_column, predictionCol="prediction", metricName="rmse"
    ).evaluate(predictions)

    if predictions.count() >= 2:
        r2 = RegressionEvaluator(
            labelCol=target_column, predictionCol="prediction", metricName="r2"
        ).evaluate(predictions)
        if not math.isfinite(r2):
            r2 = None
    else:
        r2 = None

    predictions.select(target_column, "prediction").write.mode("overwrite").parquet(
        output_uri + "regression_predictions"
    )

    write_json({
        "operation": "regression",
        "target_column": target_column,
        "feature_columns": features,
        "algorithm": "RandomForestRegressor",
        "rmse": float(rmse),
        "r2": float(r2) if r2 is not None else None,
        "train_rows": train.count(),
        "test_rows": test.count(),
    }, output_uri + "regression_summary")


def run_correlation(frame):
    numeric = numeric_columns(frame)
    if len(numeric) < 2:
        raise ValueError("Correlation analysis requires at least two numeric columns.")
    vector = VectorAssembler(inputCols=numeric, outputCol="features", handleInvalid="skip").transform(
        frame.select(*numeric).dropna()
    )
    matrix = __import__("pyspark.ml.stat", fromlist=["Correlation"]).Correlation
    corr = matrix.corr(vector, "features", "pearson").head()[0].toArray().tolist()
    results = []
    for i, left in enumerate(numeric):
        for j, right in enumerate(numeric):
            results.append({"column_1": left, "column_2": right, "pearson_correlation": float(corr[i][j])})
    spark.createDataFrame(results).coalesce(1).write.mode("overwrite").json(output_uri + "correlation_matrix")
    write_json({"operation": "correlation", "columns": numeric, "matrix": corr}, output_uri + "correlation_summary")


def run_aggregation(frame):
    if group_column not in frame.columns:
        raise ValueError(f"Group-by column '{group_column}' was not found.")
    numeric = [c for c in numeric_columns(frame) if c != group_column]
    if not numeric:
        raise ValueError("Aggregation requires at least one numeric column besides the group-by column.")
    aggregations = []
    for c in numeric:
        aggregations.extend([F.avg(c).alias(f"{c}_mean"), F.sum(c).alias(f"{c}_sum"), F.count(c).alias(f"{c}_count")])
    grouped = frame.groupBy(group_column).agg(*aggregations)
    grouped.write.mode("overwrite").parquet(output_uri + "grouped_aggregation")
    write_json({
        "operation": "aggregation",
        "group_column": group_column,
        "numeric_columns": numeric,
        "groups": grouped.count(),
    }, output_uri + "aggregation_summary")


ext = input_uri.lower().split("?")[0]
if ext.endswith(".csv"):
    df = spark.read.option("header", True).option("inferSchema", True).csv(input_uri)
elif ext.endswith(".json"):
    df = spark.read.json(input_uri)
elif ext.endswith(".parquet"):
    df = spark.read.parquet(input_uri)
else:
    raise ValueError("Unsupported input format: CSV, JSON, or Parquet required.")

if operation == "profile":
    run_profile(df)
elif operation == "clean":
    run_clean(df)
elif operation == "kmeans":
    run_kmeans(df)
elif operation == "classification":
    run_classification(df)
elif operation == "regression":
    run_regression(df)
elif operation == "correlation":
    run_correlation(df)
elif operation == "aggregation":
    run_aggregation(df)
else:
    raise ValueError(f"Unknown operation: {operation}")

write_json({
    "operation": operation,
    "elapsed_seconds": round(time.time() - started, 3),
    "completed_at_epoch": time.time(),
}, output_uri + "execution_metadata")

spark.stop()
