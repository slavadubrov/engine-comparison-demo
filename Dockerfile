# syntax=docker/dockerfile:1
# One image for the Spark, Ray and Daft containers of docker-compose.yml

FROM nvidia/cuda:12.2.2-runtime-ubuntu22.04

# Prevent interactive prompts during package installation
ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    openjdk-17-jre-headless \
    curl \
    wget \
    git \
    && rm -rf /var/lib/apt/lists/*

# Set JAVA_HOME for Spark
ENV JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
ENV PATH="${JAVA_HOME}/bin:${PATH}"

# Install Apache Spark 4.1.1 (matches pyspark 4.1.1 in uv.lock)
ENV SPARK_VERSION=4.1.1
ENV SPARK_HOME=/opt/spark
RUN curl -fsSL https://archive.apache.org/dist/spark/spark-${SPARK_VERSION}/spark-${SPARK_VERSION}-bin-hadoop3.tgz \
    | tar -xz -C /opt \
    && mv /opt/spark-${SPARK_VERSION}-bin-hadoop3 /opt/spark
ENV PATH="${SPARK_HOME}/bin:${SPARK_HOME}/sbin:${PATH}"

# Install Hadoop AWS and AWS SDK v2 JARs for S3A support (required for MinIO)
# MUST match Spark 4.1.1's bundled Hadoop version (3.4.2)
ENV HADOOP_VERSION=3.4.2
ENV AWS_SDK_VERSION=2.25.16
RUN curl -fsSL https://repo1.maven.org/maven2/org/apache/hadoop/hadoop-aws/${HADOOP_VERSION}/hadoop-aws-${HADOOP_VERSION}.jar \
    -o ${SPARK_HOME}/jars/hadoop-aws-${HADOOP_VERSION}.jar \
    && curl -fsSL https://repo1.maven.org/maven2/software/amazon/awssdk/bundle/${AWS_SDK_VERSION}/bundle-${AWS_SDK_VERSION}.jar \
    -o ${SPARK_HOME}/jars/bundle-${AWS_SDK_VERSION}.jar

# Install uv for fast package management
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Spark writes its logs and the files of a running job below /opt/spark.
RUN useradd --create-home --uid 10001 benchmark \
    && mkdir -p /app /opt/spark/logs /opt/spark/work \
    && chown benchmark /app /opt/spark/logs /opt/spark/work
WORKDIR /app
USER benchmark
ENV UV_PYTHON=3.14

# Copy project files
COPY pyproject.toml uv.lock README.md ./
COPY src/ ./src/

# Install dependencies (including distributed extras)
RUN uv sync --frozen --no-dev --extra distributed --extra notebook

# Make venv Python the default (must be AFTER uv sync creates it)
ENV PATH="/app/.venv/bin:${PATH}"
ENV PYTHONPATH="/app/src:${PYTHONPATH}"

# Configure AWS S3 endpoint for MinIO
ENV AWS_ENDPOINT_URL=http://minio:9000
ENV AWS_DEFAULT_REGION=us-east-1

# Default command
CMD ["bash"]
