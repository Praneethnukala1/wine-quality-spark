FROM apache/spark:3.5.5
WORKDIR /app

COPY target/wine-quality-spark-1.0.jar /app/
COPY ValidationDataset.csv /app/
COPY wine_quality_model /app/wine_quality_model

CMD ["/opt/spark/bin/spark-submit", "--class", "com.wine.PredictWine", "--master", "local[*]", "/app/wine-quality-spark-1.0.jar", "/app/ValidationDataset.csv"]



