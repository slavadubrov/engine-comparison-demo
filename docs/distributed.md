# Spark, Ray Data and Daft in containers

Three scripts run on a small cluster that [docker-compose.yml](../docker-compose.yml) describes. The Spark script is
close to the query in [tabular.py](../src/engine_comparison/benchmarks/tabular.py). The other two run a model on photos.

## State

- The scripts ran last in February 2026. **The cluster does not start now.** The images `minio/minio` and `minio/mc` are
  gone from Docker Hub.
- To repair it, replace the services `minio` and `minio-setup`. [rustfs/rustfs](https://hub.docker.com/r/rustfs/rustfs)
  and [chrislusf/seaweedfs](https://hub.docker.com/r/chrislusf/seaweedfs) also offer the S3 API. Nobody has tested them
  here. The scripts need the address `http://minio:9000`, the user and the password `minioadmin`, addresses that contain
  the bucket name in the path, and the buckets `lake`, `warehouse`, `bucket` and `output`.
- In December 2026 the Dockerfile, the Compose file and the scripts changed, but no container has run since. The Daft and
  the Ray script were tested without containers, on a local Ray with small random models. `make test-cluster` repeats
  these tests. It installs 2 GB of packages.

## Which containers a pipeline uses

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="diagrams/cluster-pipelines.dark.svg">
  <img alt="Spark starts in app and runs in spark-worker with 4 cores and 10 GB. Daft starts in app and runs CLIP in ray-head. Ray Data starts in ray-head and runs ResNet-50 there. ray-head has 8 CPUs, 24 GB and the only GPU. All three read from the storage minio and write to it." src="diagrams/cluster-pipelines.svg" width="840">
</picture>

- [spark_etl.py](../src/engine_comparison/distributed/spark_etl.py) reads the 12 trip files and the zone table, keeps
  trips with a fare above 10 and a distance above 0, and ranks the zones of each borough by revenue. It writes one folder
  for each borough.
- [daft_pipeline.py](../src/engine_comparison/distributed/daft_pipeline.py) reads the addresses of the 500 photos from
  `bucket/image_metadata.parquet`. A photo that cannot be read gets null instead of the 512 numbers.
- [ray_inference.py](../src/engine_comparison/distributed/ray_inference.py) sends the photos to the model in batches of
  32 and writes the path, the label and the confidence of each photo.

## Start one pipeline

You need Docker with Compose v2 and 20 GB of memory for Spark. For Daft and Ray you need 32 GB, an NVIDIA GPU and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

The ports are open to your network, and Ray and MinIO run without a real password. Use the cluster only in a network
that you trust.

```bash
make data              # the trips and the photos, 690 MB
docker compose build   # one image for all containers
```

Spark:

```bash
docker compose up -d minio minio-setup spark-master
docker compose up -d --scale spark-worker=1 spark-worker app
./scripts/upload-data.sh
./scripts/docker-run-spark.sh
```

Daft and Ray Data, one after the other, because both need the GPU:

```bash
docker compose up -d minio minio-setup ray-head app
./scripts/upload-data.sh
./scripts/docker-run-daft.sh
./scripts/docker-run-ray.sh
```

Name the services as above. A plain `docker compose up -d` also starts `ray-head`, which needs the GPU. The option
`--scale` is necessary, because `spark-worker` has zero copies in the Compose file. `docker compose down` stops
everything, and `docker compose down -v` also deletes the uploaded data.

| Service | Task | Limits | Web page |
|---|---|---|---|
| `minio` | storage for all inputs and outputs | | <http://localhost:9001> |
| `spark-master` | gives the tasks to the worker | | <http://localhost:8080> |
| `spark-worker` | runs the Spark tasks | 4 cores, 10 GB | |
| `ray-head` | runs the work of Daft and Ray Data | 1 GPU, 8 CPUs, 24 GB | <http://localhost:8265> |
| `ray-worker` | a second Ray node, which no pipeline needs | 1 GPU | |
| `app` | uploads the data, starts jobs, runs Jupyter | 8 GB | <http://localhost:8888> |

## Notebooks

```bash
docker compose exec app jupyter lab --ip 0.0.0.0 --port 8888 --no-browser \
    --notebook-dir=/app/notebook
```

- [distributed_spark.ipynb](../notebook/distributed_spark.ipynb): the steps of the Spark script, one at a time.
- [distributed_daft.ipynb](../notebook/distributed_daft.ipynb): a taxi query and the photo vectors, with the class from
  `daft_pipeline.py`.
- [distributed_ray.ipynb](../notebook/distributed_ray.ipynb): photo labels with plain Ray tasks. It does not use Ray Data.
  For Ray Data read `ray_inference.py`.

## When something fails

| Message or problem | Reason and repair |
|---|---|
| `FileNotFoundError`, empty bucket | The data are not in the storage. Run `./scripts/upload-data.sh`. |
| The Spark job waits and does nothing | There is no worker. Start one with `--scale spark-worker=1`. |
| Spark: `ClassNotFoundException` for S3A | The image has no `hadoop-aws` file. Run `docker compose build` again. |
| Spark: `NumberFormatException: "60s"` | Two versions of Hadoop are mixed. `HADOOP_VERSION` in the Dockerfile must be the version inside Spark: 3.4.2 for Spark 4.1.1. |
| Spark: `AwsCredentialsProvider` is missing | Hadoop 3.4 needs the AWS SDK version 2. The Dockerfile installs `bundle-2.25.16.jar`. |
| `ray-head` does not start | `docker compose logs ray-head` shows the reason. Without an NVIDIA GPU it cannot start. |
| The GPU has not enough memory | Run one pipeline at a time, or use `./scripts/docker-run-ray.sh --batch-size 16`. |
