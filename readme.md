# Weather Data Analysis Project Phase 8 - PySpark

## What’s new

Focus: make my weather CSV run on Spark instead of only pandas.

Functional: load CSV in Spark; keep only the weather columns I actually have; cast them to double; run basic stats (mean, median, range) on the cluster.

Environment: Google Colab (recommended by professor) so I don’t have to fix Java/Spark on Windows. I tried to run Spark in my Pycharm environment and failed. 

This project is the PySpark version of the weather app so I can show I followed the chapter on “scaling out using clusters”.

## Installation

In Colab I had to install Java and Spark first, then set the env vars, then install the right pyspark.

```bash

!apt-get install -y openjdk-11-jdk-headless >/dev/null
!wget -q https://archive.apache.org/dist/spark/spark-3.5.0/spark-3.5.0-bin-hadoop3.tgz
!tar xf spark-3.5.0-bin-hadoop3.tgz
!pip install -q pyspark==3.5.0

```
You will also need to download a Weather dataset of your choice on a website like kaggle.com

## Usage

There is 1 new file:

weather_spark_app.py – Spark run of the CSV (virtual cluster: local[*])

No changes to any of the previous files (main.py, weather_loader, wind_gust_analysis, tests, async_fetch.py, parallel_stats.py, etc...)


weather_spark_app.py
```python

import logging
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# logging same setup as rest of app
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    filename="weather_app.log",
    filemode="a"
)
console = logging.StreamHandler()
console.setLevel(logging.INFO)
console.setFormatter(logging.Formatter("%(levelname)s - %(message)s"))
logging.getLogger().addHandler(console)
logger = logging.getLogger(__name__)


def _get_spark():
    # spark local[*] / virtual cluster on one machine
    return (
        SparkSession.builder
        .appName("weather-spark")
        .master("local[*]")
        .getOrCreate()
    )


def run_spark_weather_job(
    csv_path="AustraliaWeatherData/Weather Training Data.csv",
    cols=None,
):
    if cols is None:
        cols = ["MaxTemp", "MinTemp", "Humidity9am"]

    spark = _get_spark()
    logger.info("spark session started")

    df = (
        spark.read
        .option("header", True)
        .option("inferSchema", True)
        .csv(csv_path)
    )
    logger.info("loaded csv into spark df")

    cols = [c for c in cols if c in df.columns]
    if not cols:
        logger.warning("no numeric weather columns found for spark run; skipping")
        spark.stop()
        return

    for c in cols:
        df = df.withColumn(c, df[c].cast("double"))

    aggs = []
    for c in cols:
        aggs.append(F.mean(c).alias(f"{c}_mean"))
        aggs.append(F.expr(f"percentile_approx({c}, 0.5)").alias(f"{c}_median"))
        aggs.append((F.max(c) - F.min(c)).alias(f"{c}_range"))

    out_df = df.agg(*aggs)
    out_df.show(truncate=False)

    logger.info("spark weather stats done")
    spark.stop()
    logger.info("spark session stopped")


```



## Sample Output in Colab

```
+-----------------+--------------+-------------+------------------+--------------+-------------+-----------------+------------------+-----------------+
|MaxTemp_mean     |MaxTemp_median|MaxTemp_range|MinTemp_mean      |MinTemp_median|MinTemp_range|Humidity9am_mean |Humidity9am_median|Humidity9am_range|
+-----------------+--------------+-------------+------------------+--------------+-------------+-----------------+------------------+-----------------+
|23.21851318413481|22.6          |52.2         |12.176265985687323|12.0          |42.4         |68.86637567025834|70.0              |100.0            |
+-----------------+--------------+-------------+------------------+--------------+-------------+-----------------+------------------+-----------------+

```

## Contributing

Contributions Welcome

## License

[MIT](https://choosealicense.com/licenses/mit/)