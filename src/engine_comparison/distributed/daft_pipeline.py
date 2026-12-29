"""Turn photos into vectors with Daft and the CLIP model, on a Ray cluster with a GPU.

Reads a Parquet file with photo addresses, downloads the photos, writes a Parquet
file with 512 numbers for each photo. A photo that cannot be read gets null. Every
other error stops the job.

Usage:
    DAFT_RUNNER=ray python daft_pipeline.py --input s3://bucket/image_metadata.parquet
"""

from __future__ import annotations

import argparse
import os
import time

import daft
from daft import col

MODEL = "openai/clip-vit-base-patch32"
REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
VECTOR = daft.DataType.fixed_size_list(daft.DataType.float32(), 512)


# One object, so the model is loaded once. On Ray it runs in an actor with one GPU.
@daft.cls(gpus=1, max_concurrency=1)
class ImageEmbedder:
    """CLIP ViT-B/32: 512 numbers for each photo."""

    def __init__(self):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CLIPModel.from_pretrained(MODEL, revision=REVISION)
        self.model.to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(MODEL, revision=REVISION)

    @daft.method.batch(return_dtype=VECTOR, batch_size=32)
    def __call__(self, images: daft.Series) -> list:
        import torch

        photos = images.to_pylist()
        readable = [photo for photo in photos if photo is not None]
        if not readable:
            return [None] * len(photos)
        inputs = self.processor(images=readable, return_tensors="pt").to(self.device)
        with torch.no_grad():
            # Transformers 5 keeps the 512 numbers in .pooler_output.
            features = self.model.get_image_features(**inputs).pooler_output
        vectors = iter(features.cpu().numpy())
        return [None if photo is None else next(vectors) for photo in photos]


def embed_photos(addresses: daft.DataFrame) -> daft.DataFrame:
    """Add the column "embedding" to a table with the column "image_url"."""
    photo = col("image_url").download(on_error="null").decode_image(on_error="null")
    return (
        addresses.with_column("image", photo)
        .with_column("embedding", ImageEmbedder()(col("image")))
        .exclude("image")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Turn photos into CLIP vectors.")
    parser.add_argument("--input", default="s3://bucket/image_metadata.parquet")
    parser.add_argument("--output", default="s3://bucket/embeddings/")
    args = parser.parse_args()

    s3 = daft.io.S3Config(
        endpoint_url=os.environ.get("AWS_ENDPOINT_URL", "http://minio:9000"),
        key_id=os.environ.get("AWS_ACCESS_KEY_ID", "minioadmin"),
        access_key=os.environ.get("AWS_SECRET_ACCESS_KEY", "minioadmin"),
        region_name="us-east-1",
    )
    daft.set_planning_config(default_io_config=daft.io.IOConfig(s3=s3))

    start = time.perf_counter()
    embed_photos(daft.read_parquet(args.input)).write_parquet(args.output)
    seconds = time.perf_counter() - start

    result = daft.read_parquet(args.output)
    unreadable = result.where(col("embedding").is_null())
    print(f"{result.count_rows()} photos in {seconds:.1f} s, written to {args.output}")
    print(f"Photos that could not be read: {unreadable.count_rows()}")
    result.show(5)


if __name__ == "__main__":
    main()
