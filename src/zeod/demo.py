"""Demo mode: the whole label -> build-dataset path with no model, no GPU and no key.

``zeod demo`` (or ``zeod --demo``) draws a handful of synthetic "workers" -
a body, a head and, for some, a helmet - into ``<out>/images``, labels them
with the existing :class:`MockBackend`, whose answers are the JSON a real VLM
would return for the boxes we drew, then builds the YOLO dataset and prints
its statistics. Everything stays under ``<out>``, so the real ``images/``,
``labels_raw.json`` and ``dataset/`` are never touched.
"""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path

from PIL import Image, ImageDraw

from zeod.config import AppConfig
from zeod.labeling.backend import MockBackend

logger = logging.getLogger(__name__)

IMAGE_SIZE = (320, 240)
DEFAULT_N_IMAGES = 8


def make_synthetic_images(images_dir: Path, n: int = DEFAULT_N_IMAGES, seed: int = 42) -> dict[str, list[dict]]:
    """Draw ``n`` synthetic images and return the ground-truth detections per image stem.

    The detections use the VLM's own answer format: ``[{"label", "bbox"}]`` with
    the bbox around the head in pixel coordinates.
    """
    rng = random.Random(seed)
    images_dir.mkdir(parents=True, exist_ok=True)
    truth: dict[str, list[dict]] = {}
    width, height = IMAGE_SIZE
    for i in range(n):
        image = Image.new("RGB", IMAGE_SIZE, color=(rng.randint(150, 200),) * 3)
        draw = ImageDraw.Draw(image)
        detections = []
        n_people = rng.randint(1, 3)
        slot = width // n_people
        for p in range(n_people):
            head = rng.randint(22, 34)
            cx = slot * p + slot // 2 + rng.randint(-10, 10)
            top = rng.randint(30, 90)
            x0, y0, x1, y1 = cx - head // 2, top, cx + head // 2, top + head
            # body, then head, then (maybe) a yellow helmet over the top half of the head
            draw.rectangle([x0 - 8, y1, x1 + 8, min(height - 1, y1 + head * 3)], fill=(40, 70, 140))
            draw.ellipse([x0, y0, x1, y1], fill=(225, 180, 150))
            helmet = rng.random() < 0.5
            if helmet:
                draw.pieslice([x0 - 3, y0 - 3, x1 + 3, y1], 180, 360, fill=(250, 210, 0))
            detections.append({"label": "helmet" if helmet else "no_helmet", "bbox": [x0, y0, x1, y1]})
        stem = f"hard_hat_workers{i}"
        image.save(images_dir / f"{stem}.png")
        truth[stem] = detections
    return truth


def recorded_responder(truth: dict[str, list[dict]]):
    """A MockBackend responder that answers with the recorded JSON for each image."""

    def respond(image_path: Path) -> str:
        return json.dumps(truth.get(image_path.stem, []))

    return respond


def demo_config(config: AppConfig, out_dir: Path) -> AppConfig:
    """A copy of ``config`` whose relative paths resolve inside ``out_dir``, trained on CPU in seconds."""
    demo = config.model_copy(deep=True)
    demo.project_root = out_dir
    demo.train.epochs = 1
    demo.train.imgsz = 160
    demo.train.batch = 4
    demo.train.device = "cpu"
    demo.evaluate.device = "cpu"
    return demo


def run_demo(config: AppConfig, out_dir: Path, n_images: int = DEFAULT_N_IMAGES) -> AppConfig:
    """Generate images and label them with the mock backend; return the config pointing at ``out_dir``."""
    from zeod.labeling.pipeline import label_images

    out_dir.mkdir(parents=True, exist_ok=True)
    demo = demo_config(config, out_dir)
    images_dir = demo.resolve(demo.paths.images_dir)
    labels_raw_path = demo.resolve(demo.paths.labels_raw_path)
    # A demo always starts from scratch, so a second run gives the same output.
    labels_raw_path.unlink(missing_ok=True)

    truth = make_synthetic_images(images_dir, n=n_images, seed=config.seed)
    logger.info("Demo: drew %d synthetic images in %s", len(truth), images_dir)
    logger.info("Demo: labeling with MockBackend (recorded JSON answers, no llama-server)")
    label_images(
        image_paths=sorted(images_dir.glob("hard_hat_workers*.png")),
        backend=MockBackend(responder=recorded_responder(truth)),
        system_prompt=demo.labeling.system_prompt,
        user_prompt=demo.labeling.user_prompt,
        temperature=demo.labeling.temperature,
        max_tokens=demo.labeling.max_tokens,
        labels_raw_path=labels_raw_path,
        checkpoint_every=demo.labeling.checkpoint_every,
        resume=False,
    )
    logger.info("Demo: labels written to %s", labels_raw_path)
    return demo
