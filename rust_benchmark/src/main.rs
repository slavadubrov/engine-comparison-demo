//! The taxi query and the image job of the Python benchmarks, in Rust.
//!
//! The timer covers the same steps as in Python. The program writes its results
//! to benchmarks/, where `make report` finds them.

use std::path::{Path, PathBuf};
use std::time::Instant;

use chrono::{SecondsFormat, Utc};
use glob::glob;
use image::imageops::{resize, FilterType};
use polars::prelude::*;
use rayon::prelude::*;
use serde_json::{json, Value};

const RUNS: usize = 3;
const N_IMAGES: usize = 500;

const TRIPS: &str = "../.data/nyc_taxi/yellow_tripdata_2024-*.parquet";
const ZONES: &str = "../.data/nyc_taxi/taxi_zone_lookup.csv";
const IMAGES: &str = "../.data/food101/*.jpg";
const RESULTS: &str = "../benchmarks";

/// Run the job RUNS times. Return the seconds of every run and the last result.
fn timeit<T>(job: impl Fn() -> T) -> (Vec<f64>, T) {
    let mut seconds = Vec::new();
    loop {
        let start = Instant::now();
        let result = job();
        seconds.push(start.elapsed().as_secs_f64());
        if seconds.len() == RUNS {
            return (seconds, result);
        }
    }
}

fn median(seconds: &[f64]) -> f64 {
    let mut sorted = seconds.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[sorted.len() / 2]
}

/// The query of `bench_polars` in tabular.py.
fn taxi_query() -> PolarsResult<DataFrame> {
    let zones = LazyCsvReader::new(ZONES.into()).finish()?;
    LazyFrame::scan_parquet(TRIPS.into(), Default::default())?
        .filter(col("fare_amount").gt(lit(10.0)))
        .join(
            zones,
            [col("PULocationID")],
            [col("LocationID")],
            JoinArgs::new(JoinType::Inner),
        )
        .group_by([col("Borough"), col("Zone")])
        .agg([
            col("total_amount").sum().alias("revenue"),
            len().alias("trips"),
            col("tip_amount").mean().alias("avg_tip"),
        ])
        .sort(
            ["revenue"],
            SortMultipleOptions::default().with_order_descending(true),
        )
        .limit(20)
        // Python uses the streaming engine by default, Rust the older in-memory engine.
        .collect_with_engine(Engine::Streaming)
        .map(|result| result.unwrap_single())
}

/// Read each photo, decode it to RGB and resize it, on all cores.
/// A broken photo stops the program, so that every engine does the same work.
fn resize_photos(paths: &[PathBuf]) -> Vec<image::RgbImage> {
    paths
        .par_iter()
        .map(|path| {
            let photo = image::open(path)
                .unwrap_or_else(|error| panic!("{}: {error}", path.display()))
                .to_rgb8();
            resize(&photo, 224, 224, FilterType::Triangle)
        })
        .collect()
}

/// The version of a crate in Cargo.lock.
fn locked_version(name: &str) -> &'static str {
    include_str!("../Cargo.lock")
        .split("[[package]]")
        .find_map(|package| {
            package
                .trim_start()
                .strip_prefix(&format!("name = \"{name}\"\nversion = \""))?
                .split('"')
                .next()
        })
        .expect("the crate is in Cargo.lock")
}

/// Print the seconds and write the result file, with the keys of the Python scripts.
fn save(
    benchmark: &str,
    engine: &str,
    operation: &str,
    version: &str,
    dataset: Value,
    seconds: &[f64],
) {
    println!("  {engine}, version {version}: {seconds:.2?} s");
    let report = json!({
        "benchmark": benchmark,
        "timestamp": Utc::now().to_rfc3339_opts(SecondsFormat::Secs, false),
        "dataset": dataset,
        "versions": {engine: version},
        "results": {engine: {operation: median(seconds)}},
        "run_seconds": {engine: seconds},
    });
    let path = Path::new(RESULTS).join(format!("rust_{benchmark}_results.json"));
    std::fs::write(&path, format!("{report:#}\n")).expect("write the result file");
    println!("  Results: {}", path.display());
}

fn main() -> PolarsResult<()> {
    let photos: Vec<PathBuf> = glob(IMAGES)
        .expect("a valid pattern")
        .filter_map(Result::ok)
        .take(N_IMAGES)
        .collect();
    if photos.is_empty() || !Path::new(ZONES).exists() {
        eprintln!("No data in ../.data. Run `make data` first.");
        std::process::exit(1);
    }

    println!("Taxi query");
    let (seconds, top_zones) = timeit(taxi_query);
    println!("{}", top_zones?.head(Some(3)));
    let rows = LazyFrame::scan_parquet(TRIPS.into(), Default::default())?
        .select([len()])
        .collect()?
        .column("len")?
        .u32()?
        .get(0);
    let dataset = json!({"name": "NYC Yellow Taxi", "rows": rows});
    save(
        "tabular",
        "Polars-rs",
        "ETL Pipeline",
        polars::VERSION,
        dataset,
        &seconds,
    );

    println!("Image job");
    let (seconds, resized) = timeit(|| resize_photos(&photos));
    let dataset = json!({
        "name": "Food-101",
        "images": resized.len(),
        "target_size": [224, 224],
    });
    save(
        "multimodal",
        "Rust image",
        "Total Pipeline",
        locked_version("image"),
        dataset,
        &seconds,
    );
    Ok(())
}
