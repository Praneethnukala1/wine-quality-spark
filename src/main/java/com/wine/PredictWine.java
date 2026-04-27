package com.wine;

import org.apache.spark.sql.*;
import org.apache.spark.ml.feature.VectorAssembler;
import org.apache.spark.ml.classification.RandomForestClassificationModel;
import org.apache.spark.ml.evaluation.MulticlassClassificationEvaluator;

public class PredictWine {
    public static void main(String[] args) {

        SparkSession spark = SparkSession.builder()
                .appName("Wine Quality Prediction")
                .master("local[*]")
                .getOrCreate();

        Dataset<Row> testData = spark.read()
                .option("header", "true")
                .option("sep", ";")
                .option("inferSchema", "true")
                .option("quote", "\"")
                .csv(args[0]);

        for (String col : testData.columns()) {
            testData = testData.withColumnRenamed(col, col.replace("\"", "").trim());
        }

        String[] featureCols = {
                "fixed acidity",
                "volatile acidity",
                "citric acid",
                "residual sugar",
                "chlorides",
                "free sulfur dioxide",
                "total sulfur dioxide",
                "density",
                "pH",
                "sulphates",
                "alcohol"
        };

        VectorAssembler assembler = new VectorAssembler()
                .setInputCols(featureCols)
                .setOutputCol("features");

        Dataset<Row> finalData = assembler.transform(testData);

        RandomForestClassificationModel model =
                RandomForestClassificationModel.load("wine_quality_model");

        Dataset<Row> predictions = model.transform(finalData);

        predictions.select("quality", "prediction").show(20);

        MulticlassClassificationEvaluator evaluator =
                new MulticlassClassificationEvaluator()
                        .setLabelCol("quality")
                        .setPredictionCol("prediction")
                        .setMetricName("f1");

        double f1 = evaluator.evaluate(predictions);

        System.out.println("===================================");
        System.out.println("Prediction F1 Score: " + f1);
        System.out.println("===================================");

        spark.stop();
    }
}

