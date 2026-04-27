package com.wine;

import org.apache.spark.sql.*;
import org.apache.spark.ml.feature.VectorAssembler;
import org.apache.spark.ml.classification.RandomForestClassifier;
import org.apache.spark.ml.classification.RandomForestClassificationModel;
import org.apache.spark.ml.evaluation.MulticlassClassificationEvaluator;

public class TrainModel {
    public static void main(String[] args) throws Exception {

        SparkSession spark = SparkSession.builder()
                .appName("Wine Quality Training")
                .getOrCreate();

        Dataset<Row> training = spark.read()
                .option("header", "true")
                .option("sep", ";")
                .option("inferSchema", "true")
                .option("quote", "\"")
                .csv(args[0])
                .repartition(6);

        Dataset<Row> validation = spark.read()
                .option("header", "true")
                .option("sep", ";")
                .option("inferSchema", "true")
                .option("quote", "\"")
                .csv(args[1])
                .repartition(6);

        // Clean column names by removing extra quotation marks
        for (String col : training.columns()) {
            training = training.withColumnRenamed(col, col.replace("\"", "").trim());
        }

        for (String col : validation.columns()) {
            validation = validation.withColumnRenamed(col, col.replace("\"", "").trim());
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

        Dataset<Row> trainData = assembler.transform(training)
                .select("features", "quality");

        Dataset<Row> validationData = assembler.transform(validation)
                .select("features", "quality");

        RandomForestClassifier rf = new RandomForestClassifier()
                .setLabelCol("quality")
                .setFeaturesCol("features")
                .setNumTrees(10)
                .setMaxDepth(5)
                .setSeed(42);

        RandomForestClassificationModel model = rf.fit(trainData);

        Dataset<Row> predictions = model.transform(validationData);

        MulticlassClassificationEvaluator evaluator =
                new MulticlassClassificationEvaluator()
                        .setLabelCol("quality")
                        .setPredictionCol("prediction")
                        .setMetricName("f1");

        double f1 = evaluator.evaluate(predictions);

        System.out.println("===================================");
        System.out.println("F1 Score: " + f1);
        System.out.println("===================================");

       // model.write().overwrite().save("wine_quality_model");

        spark.stop();
    }
}



