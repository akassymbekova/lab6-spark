# Scenario B code - Feature Ablation

from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

spark = SparkSession.builder.appName("CustomerChurnPipeline_NoCategorical").getOrCreate()

# 1) Data Loading
data = spark.read.csv(
    "hdfs:///user/hadoop/churn_input/Churn_Modelling.csv",
    header=True,
    inferSchema=True
)

# Select only numerical columns + label
data = data.select(
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "EstimatedSalary",
    "Exited"
)

# 2) Feature Vector Assembly (numerical only)
assembler = VectorAssembler(
    inputCols=[
        "CreditScore",
        "Age",
        "Tenure",
        "Balance",
        "NumOfProducts",
        "EstimatedSalary"
    ],
    outputCol="features"
)

# 3) Feature Scaling
scaler = StandardScaler(
    inputCol="features",
    outputCol="scaledFeatures",
    withStd=True,
    withMean=False
)

# 4) Model Training
lr = LogisticRegression(
    labelCol="Exited",
    featuresCol="scaledFeatures",
    maxIter=50
)

pipeline = Pipeline(stages=[
    assembler,
    scaler,
    lr
])

# Train model
model = pipeline.fit(data)

# 5) Prediction
predictions = model.transform(data)
predictions.select("Exited", "prediction", "probability").show(10, truncate=False)

# 6) Evaluation
evaluator = MulticlassClassificationEvaluator(
    labelCol="Exited",
    predictionCol="prediction",
    metricName="accuracy"
)

accuracy = evaluator.evaluate(predictions)
print("Accuracy (no categorical features):", accuracy)

spark.stop()