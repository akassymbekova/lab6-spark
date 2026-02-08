# Initial code

from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

spark = SparkSession.builder.appName("CustomerChurnPipeline").getOrCreate()

# 1) Data Loading (HDFS)
data = spark.read.csv(
    "hdfs:///user/hadoop/churn_input/Churn_Modelling.csv",
    header=True,
    inferSchema=True
)

# Select only columns we use (keeps it clean + avoids accidental string columns)
cols = [
    "CreditScore", "Geography", "Gender", "Age", "Tenure", "Balance",
    "NumOfProducts", "EstimatedSalary", "Exited"
]
data = data.select(*cols)

# 2) Categorical Encoding
geo_indexer = StringIndexer(inputCol="Geography", outputCol="GeographyIndex", handleInvalid="keep")
gender_indexer = StringIndexer(inputCol="Gender", outputCol="GenderIndex", handleInvalid="keep")

encoder = OneHotEncoder(
    inputCols=["GeographyIndex", "GenderIndex"],
    outputCols=["GeographyVec", "GenderVec"]
)

# 3) Feature Vector Assembly
assembler = VectorAssembler(
    inputCols=[
        "CreditScore", "Age", "Tenure", "Balance",
        "NumOfProducts", "EstimatedSalary",
        "GeographyVec", "GenderVec"
    ],
    outputCol="features"
)

# 4) Feature Scaling
scaler = StandardScaler(
    inputCol="features",
    outputCol="scaledFeatures",
    withStd=True,
    withMean=False
)

# 5) Model Training
lr = LogisticRegression(
    labelCol="Exited",
    featuresCol="scaledFeatures",
    maxIter=50
)

pipeline = Pipeline(stages=[
    geo_indexer,
    gender_indexer,
    encoder,
    assembler,
    scaler,
    lr
])

# Fit pipeline
model = pipeline.fit(data)

# 6) Prediction
predictions = model.transform(data)

predictions.select("Exited", "prediction", "probability").show(10, truncate=False)

# 7) Evaluation (accuracy)
evaluator = MulticlassClassificationEvaluator(
    labelCol="Exited",
    predictionCol="prediction",
    metricName="accuracy"
)

accuracy = evaluator.evaluate(predictions)
print("Accuracy:", accuracy)

spark.stop()