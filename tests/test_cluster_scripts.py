"""The Daft and the Ray script on this computer, with models that have random weights.

Runs only with the extra "distributed" (`make test-cluster`). Downloads nothing.
"""

import os
import subprocess
import sys

import daft
import numpy as np
import pyarrow.parquet as pq
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
torchvision_models = pytest.importorskip("torchvision.models")
pytest.importorskip("ray")


@pytest.fixture
def photos(tmp_path):
    folder = tmp_path / "photos"
    folder.mkdir()
    noise = np.random.default_rng(0)
    paths = [folder / f"photo_{i}.jpg" for i in range(3)]
    for path in paths:
        Image.fromarray(noise.integers(0, 255, (300, 200, 3), "uint8")).save(path)
    return [str(path) for path in paths]


@pytest.fixture
def small_clip(monkeypatch):
    torch.manual_seed(0)
    layer = {"num_hidden_layers": 1, "num_attention_heads": 2, "intermediate_size": 64}
    config = transformers.CLIPConfig(
        text_config=layer | {"hidden_size": 64, "vocab_size": 100},
        vision_config=layer | {"hidden_size": 768, "patch_size": 32},
        projection_dim=512,
    )
    model = transformers.CLIPModel(config)
    processor = transformers.CLIPImageProcessor()
    monkeypatch.setattr(
        transformers.CLIPModel, "from_pretrained", lambda *args, **kwargs: model
    )
    monkeypatch.setattr(
        transformers.CLIPProcessor, "from_pretrained", lambda *args, **kwargs: processor
    )


def test_daft_vectors(photos, small_clip, tmp_path):
    from engine_comparison.distributed.daft_pipeline import embed_photos

    broken = tmp_path / "broken.jpg"
    broken.write_bytes(b"not a photo")

    def vectors(paths):
        table = daft.from_pydict({"image_url": paths})
        return embed_photos(table).to_pydict()["embedding"]

    together = vectors([photos[0], str(broken), *photos[1:]])
    assert together.pop(1) is None
    for path, vector in zip(photos, together, strict=True):
        assert len(vector) == 512
        assert np.any(vector)
        np.testing.assert_allclose(vector, vectors([path])[0], atol=1e-4)


def test_ray_labels_without_gpu(photos, tmp_path):
    weights = torchvision_models.ResNet50_Weights.DEFAULT
    cache = tmp_path / "torch" / "hub" / "checkpoints"
    cache.mkdir(parents=True)
    model = torchvision_models.resnet50(weights=None)
    torch.save(model.state_dict(), cache / weights.url.rsplit("/", 1)[1])

    code = """
import functools, ray
from engine_comparison.distributed import ray_inference
ray.init = functools.partial(ray.init, num_cpus=2, num_gpus=0, include_dashboard=False)
ray_inference.main()
"""
    output = tmp_path / "predictions"
    env = {
        "TORCH_HOME": str(tmp_path / "torch"),
        "RAY_USAGE_STATS_ENABLED": "0",
        # Below `uv run` Ray starts its workers with the same `uv run` command, and
        # `make check` runs without the extra that contains Ray.
        "RAY_ENABLE_UV_RUN_RUNTIME_ENV": "0",
    }
    # The timeout ends the test when Ray waits for a GPU.
    subprocess.run(
        [sys.executable, "-c", code]
        + ["--input", str(tmp_path / "photos"), "--output", str(output)],
        env=os.environ | env,
        check=True,
        timeout=60,
    )
    rows = pq.read_table(output).to_pylist()
    assert sorted(row["path"] for row in rows) == photos
    assert all(row["prediction"] in weights.meta["categories"] for row in rows)
