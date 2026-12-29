"""Label photos with Ray Data and the ResNet-50 model, on a Ray cluster with a GPU.

Ray reads the photos, sends them in batches to an actor that keeps the model, and
writes a Parquet file with the path, the label and the confidence of each photo.

Usage:
    RAY_ADDRESS=auto python ray_inference.py --input s3://bucket/images/
"""

from __future__ import annotations

import argparse
import time

import ray


class ImageClassifier:
    """ResNet-50. Ray creates one object for each worker and calls it for every batch."""

    def __init__(self):
        import torch
        from torchvision.models import ResNet50_Weights, resnet50

        weights = ResNet50_Weights.DEFAULT
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = resnet50(weights=weights).to(self.device).eval()
        self.preprocess = weights.transforms()
        self.categories = weights.meta["categories"]

    def __call__(self, batch: dict) -> dict:
        import torch

        images = [torch.from_numpy(image).permute(2, 0, 1) for image in batch["image"]]
        inputs = torch.stack([self.preprocess(image) for image in images])
        with torch.no_grad():
            scores = self.model(inputs.to(self.device)).softmax(dim=1)
        confidence, label = scores.max(dim=1)
        return {
            "path": batch["path"],
            "prediction": [self.categories[i] for i in label.tolist()],
            "confidence": confidence.cpu().numpy(),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Label photos with ResNet-50.")
    parser.add_argument("--input", default="s3://bucket/images/")
    parser.add_argument("--output", default="s3://bucket/predictions/")
    parser.add_argument("--gpu-workers", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    ray.init()
    gpus = int(ray.cluster_resources().get("GPU", 0))
    workers = max(1, min(args.gpu_workers, gpus))
    print(f"GPUs in the cluster: {gpus}, workers: {workers}")

    start = time.perf_counter()
    photos = ray.data.read_images(args.input, mode="RGB", include_paths=True)
    predictions = photos.map_batches(
        ImageClassifier,
        compute=ray.data.ActorPoolStrategy(size=workers),
        # Ray waits without an end for a GPU that the cluster does not have.
        num_gpus=1 if gpus else 0,
        batch_size=args.batch_size,
    )
    predictions.write_parquet(args.output)
    seconds = time.perf_counter() - start

    result = ray.data.read_parquet(args.output)
    print(f"{result.count()} photos in {seconds:.1f} s, written to {args.output}")
    result.show(5)
    print("Most frequent labels:")
    print(result.to_pandas()["prediction"].value_counts().head(5).to_string())

    ray.shutdown()


if __name__ == "__main__":
    main()
