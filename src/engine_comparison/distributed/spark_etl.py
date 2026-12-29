"""Rank the taxi zones of each borough by revenue, on a Spark cluster.

Reads the trips and the zone table, keeps trips with a fare over 10 and a distance
over 0, joins the zones, sums the revenue by zone and ranks the zones inside each
borough. Writes one folder of Parquet files for each borough.

This is close to the query in benchmarks/tabular.py but not the same: tabular.py
has no filter on the distance and returns the 20 zones with the highest revenue.

Usage:
    spark-submit spark_etl.py \\
        --orders "s3a://lake/taxi/*.parquet" \\
        --zones  s3a://lake/taxi/taxi_zone_lookup.csv \\
        --output s3a://warehouse/taxi_report/
"""

from __future__ import annotations

import argparse
import time

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window


def create_session() -> SparkSession:
    return (
        SparkSession.builder.appName("engine-comparison-taxi-report")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .config("spark.sql.adaptive.skewJoin.enabled", "true")
        .config("spark.sql.parquet.filterPushdown", "true")
        .getOrCreate()
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--orders", default="s3a://lake/taxi/*.parquet")
    parser.add_argument("--zones", default="s3a://lake/taxi/taxi_zone_lookup.csv")
    parser.add_argument("--output", default="s3a://warehouse/taxi_report/")
    args = parser.parse_args()

    spark = create_session()
    t0 = time.perf_counter()

    trips = spark.read.parquet(args.orders)
    zones = (
        spark.read.option("header", "true")
        .option("inferSchema", "true")
        .csv(args.zones)
    )

    window = Window.partitionBy("Borough").orderBy(F.desc("revenue"))

    report = (
        trips.filter((F.col("fare_amount") > 10.0) & (F.col("trip_distance") > 0))
        .join(zones, trips["PULocationID"] == zones["LocationID"], "inner")
        .groupBy("Borough", "Zone")
        .agg(
            F.sum("total_amount").alias("revenue"),
            F.count("*").alias("trips"),
            F.avg("tip_amount").alias("avg_tip"),
            F.avg("trip_distance").alias("avg_distance"),
        )
        .withColumn("rank", F.row_number().over(window))
        .orderBy("Borough", "rank")
    )

    report.cache()
    report.write.partitionBy("Borough").mode("overwrite").parquet(args.output)

    elapsed = time.perf_counter() - t0
    row_count = report.count()

    stats = report.agg(
        F.sum("revenue").alias("total_revenue"),
        F.sum("trips").alias("total_trips"),
        F.countDistinct("Borough").alias("boroughs"),
        F.countDistinct("Zone").alias("zones"),
    ).collect()[0]

    print(f"\n{row_count:,} rows in {elapsed:.1f} s, written to {args.output}")
    print(f"  Total revenue: ${stats['total_revenue']:,.2f}")
    print(f"  Total trips:   {stats['total_trips']:,}")
    print(f"  Boroughs: {stats['boroughs']}  |  Zones: {stats['zones']}")

    print("\nThe three zones with the highest revenue in each borough:")
    report.filter(F.col("rank") <= 3).show(20, truncate=False)

    spark.stop()


if __name__ == "__main__":
    main()
