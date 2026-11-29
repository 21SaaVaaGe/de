
import argparse

from pyspark.sql import SparkSession, Window, functions as F


def build(crimes_path, codes_path, output_path):
    spark = SparkSession.builder.appName("boston-crime-mart").getOrCreate()
    try:
        crimes = spark.read.option("header", True).option("inferSchema", True).csv(crimes_path)
        codes = spark.read.option("header", True).csv(codes_path)

        # Duplicate source records should not increase district counts.
        crimes = crimes.dropDuplicates().withColumn(
            "occurred_at", F.to_timestamp("OCCURRED_ON_DATE")
        ).withColumn("latitude", F.col("Lat").cast("double")).withColumn(
            "longitude", F.col("Long").cast("double")
        ).filter(
            F.col("DISTRICT").isNotNull()
            & (F.trim("DISTRICT") != "")
            & F.col("occurred_at").isNotNull()
            & F.col("OFFENSE_CODE").isNotNull()
        )

        # The code list contains repeated codes; pick one name deterministically.
        code_types = codes.select(
            F.col("CODE").cast("int").alias("code"),
            F.trim(F.split(F.col("NAME"), "-").getItem(0)).alias("crime_type"),
        ).filter(
            F.col("code").isNotNull() & F.col("crime_type").isNotNull()
            & (F.col("crime_type") != "")
        ).groupBy("code").agg(F.min("crime_type").alias("crime_type"))

        incidents = crimes.join(
            code_types, crimes.OFFENSE_CODE.cast("int") == code_types.code, "left"
        ).withColumn("district", F.trim("DISTRICT"))

        totals = incidents.groupBy("district").agg(
            F.count("*").alias("crimes_total"),
            F.avg(F.when(F.col("latitude").between(-90, 90) & (F.col("latitude") != 0), F.col("latitude"))).alias("lat"),
            F.avg(F.when(F.col("longitude").between(-180, 180) & (F.col("longitude") != 0), F.col("longitude"))).alias("lng"),
        )
        monthly = incidents.groupBy(
            "district", F.date_format("occurred_at", "yyyy-MM").alias("year_month")
        ).count().groupBy("district").agg(
            F.expr("percentile_approx(count, 0.5)").alias("crimes_monthly")
        )
        counts = incidents.filter(F.col("crime_type").isNotNull()).groupBy(
            "district", "crime_type"
        ).count()
        ranked = counts.withColumn(
            "rank", F.row_number().over(
                Window.partitionBy("district").orderBy(F.desc("count"), F.asc("crime_type"))
            )
        ).filter(F.col("rank") <= 3)
        frequent = ranked.groupBy("district").agg(
            F.expr("concat_ws(', ', transform(sort_array(collect_list(named_struct('rank', rank, 'crime_type', crime_type))), x -> x.crime_type))").alias("frequent_crime_types")
        )

        mart = totals.join(monthly, "district").join(frequent, "district", "left").select(
            "district", "crimes_total", "crimes_monthly", "frequent_crime_types", "lat", "lng"
        )
        mart.coalesce(1).write.mode("overwrite").parquet(output_path)
    finally:
        spark.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("crimes_csv")
    parser.add_argument("offense_codes_csv")
    parser.add_argument("output_folder")
    args = parser.parse_args()
    build(args.crimes_csv, args.offense_codes_csv, args.output_folder)
