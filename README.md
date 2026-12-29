# Pandas, Polars, DataFusion and Daft on the same query

This repository times one query over 41 million taxi trips in four Python data engines on your computer, and one image
job on 500 photos.

Use it when you think about replacing Pandas. You see how much time another engine saves with the cores that your job
gets, and you can read the same query in four APIs. It belongs to the article
[Data Processing Engines: Polars, DataFusion, Ray, and Spark](https://slavadubrov.com/blog/2026/02/21/modern-data-processing-engines/).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/time-by-cores.dark.svg">
  <img alt="Seconds for the query by the number of threads. With one thread Polars needs 0.85 seconds, DataFusion 1.39, Pandas 1.87 and Daft 2.85. With 18 threads Pandas still needs 1.53 seconds, because it uses one or two cores. Polars, DataFusion and Daft use 7 to 13 cores and need 0.07 to 0.36 seconds." src="docs/diagrams/time-by-cores.svg" width="840">
</picture>

Check first how many cores your job gets. Pandas uses one or two, even when it may use 18. With one core, as in many
small containers, Polars needs less than half the time of Pandas and DataFusion three quarters of it. Daft is slower than
Pandas with one core and faster from two cores on.

The version matters too. Polars 1.37.1 from January 2026 needed 1.87 s with one thread and 0.32 s with 18, measured on
the same day as the numbers below. Test the versions that you would use.

## Results

| | Taxi query, 1 thread | Taxi query, 18 threads | 500 photos |
|---|---:|---:|---:|
| Pandas 3.1.2 | 1.87 s | 1.53 s | 0.51 s |
| Polars 2.2.0 | 0.85 s | 0.07 s | |
| DataFusion 56.0.0 | 1.39 s | 0.21 s | |
| Daft 0.7.26 | 2.85 s | 0.36 s | 0.18 s |
| Rust with polars 0.55.2 and image 0.25.10 | | 0.09 s | 0.05 s |

Each number is the median of three runs on 29 December 2026: Apple M5 Max, 18 cores, 64 GB, Python 3.14. They come from
[thread_results.json](benchmarks/thread_results.json), [multimodal_results.json](benchmarks/multimodal_results.json) and
the two `rust_` files next to them. A run seven minutes earlier differed by up to 7%.

Calling Polars from Rust does not make the query faster, because Polars does the work in Rust in both cases. The photos
are different: the Rust program decodes and resizes them in a quarter of the time of Daft.

## What is timed

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/same-query-four-engines.dark.svg">
  <img alt="The five steps of the query and the call that each engine uses: read 41,169,720 trips, keep 28,023,627 with a fare above 10 dollars, join 265 zones, sum up 261 zones, sort by revenue and keep 20. Pandas runs each step at once. The other three plan the steps and run them together in the last call. All four return the same 20 rows, or the script stops." src="docs/diagrams/same-query-four-engines.svg" width="840">
</picture>

- **Column names.** Without the list of columns, Pandas reads all 19. One run then needs 2.3 s and 19 GB of memory
  instead of 1.7 s and 7 GB.
- **Memory of Daft.** Daft gives freed memory back to the system at once. With `_RJEM_MALLOC_CONF=dirty_decay_ms:500` it
  keeps this memory for half a second, and the query needs 0.21 s instead of 0.30 s. `import polars` before `import daft`
  has the same effect, because Polars sets this variable. The scripts measure Daft with its own setting.
- **First run.** Daft starts its runner in the first run. This adds 0.7 s to the query and 1.1 s to the image job. The
  median hides it, but the scripts print every run.
- **Image job.** Pandas and Daft read 500 JPEG files, decode them and resize them to 224×224 pixels. Pandas calls Pillow
  for one photo after the other. Daft has its own image functions and uses all cores. Polars and DataFusion have no image
  functions.

## Run it

You need [uv](https://docs.astral.sh/uv/), 690 MB of disk space for the data, 850 MB for the packages and 17 GB of
free memory. You need no account and no key.

```bash
git clone https://github.com/slavadubrov/engine-comparison-demo.git
cd engine-comparison-demo
make setup          # install the packages
make data           # download the trips and the photos, once
make bench          # time both jobs, about 20 seconds
make bench-threads  # time the query with 1, 2, 4, 8 and all cores, about one minute
```

Each script prints every run and writes a JSON file with the versions to `benchmarks/`. `make bench` also draws a chart
for each job.

The same without Make, with options:

```bash
uv sync
uv run python -m engine_comparison.benchmarks.tabular --runs 5
uv run python -m engine_comparison.benchmarks.multimodal --runs 5
```

| Option | Script | Meaning |
|---|---|---|
| `--runs 5` | both | runs of each engine, 3 by default. The query needs 11 GB of memory for one run, 17 GB for three and 18 GB for five |
| `--threads 1` | `tabular` | threads that each engine may use, for example the number of cores of your container |
| `--year 2025` | `tabular` | another complete year of trips, 830 MB more to download |
| `--images 1000` | `multimodal` | number of photos |

To test newer versions, run `uv lock --upgrade` before `uv sync`. To time both jobs in Rust, install
[Rust](https://rustup.rs) and run `make bench-rust`. `make report` then prints the results of Python and Rust together.

## Time your own query

1. In [tabular.py](src/engine_comparison/benchmarks/tabular.py), replace the body of `job()` in the four `bench_`
   functions. Read the files inside `job()`, so that the timer counts it.
2. Write the columns that Pandas has to read into `TRIP_COLUMNS`, and the columns of your result into `RESULT_COLUMNS`.
3. For files other than the taxi trips, change the two paths in `main()`.
4. Run the script. `check_results()` compares the rows of each engine with those of Pandas and stops when one engine
   returns something else. Sort your result, because the order counts too.

## Spark, Ray Data and Daft in containers

[docker-compose.yml](docker-compose.yml) describes a small cluster for three more scripts: a taxi report with Spark, photo
vectors with Daft and photo labels with Ray Data. The last two need an NVIDIA GPU.

They ran last in February 2026. The cluster does not start now, because the MinIO images that it uses are gone from
Docker Hub. Read the scripts and the notebooks for [Spark](notebook/distributed_spark.ipynb),
[Ray](notebook/distributed_ray.ipynb) and [Daft](notebook/distributed_daft.ipynb) as examples.
[docs/distributed.md](docs/distributed.md) shows how the parts work together and what to replace.

## Development

`make help` lists all commands. `make check` runs the linter, the type checker, the security scan and the tests. The tests
need neither the data nor the internet. Python 3.14 is the default, 3.12 is the oldest version.

The trips come from the [NYC Taxi & Limousine Commission](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page),
the photos from [Food-101](https://huggingface.co/datasets/ethz/food101).

[MIT License](LICENSE)
