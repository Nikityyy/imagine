from __future__ import annotations

import hashlib
import os
import random
import shutil
import sqlite3
import textwrap
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Lock
from threading import Thread
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
SESSION_DIR = DATA_DIR / "session"
LIKED_DIR = DATA_DIR / "liked"
DB_PATH = DATA_DIR / "imagine.db"

DATA_DIR.mkdir(exist_ok=True)
if SESSION_DIR.exists():
    shutil.rmtree(SESSION_DIR)
SESSION_DIR.mkdir(parents=True, exist_ok=True)
LIKED_DIR.mkdir(parents=True, exist_ok=True)


def init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS liked_images (
                id TEXT PRIMARY KEY,
                prompt TEXT NOT NULL,
                source_prompt TEXT NOT NULL,
                aspect_ratio REAL NOT NULL,
                created_at REAL NOT NULL,
                file_name TEXT NOT NULL
            )
            """
        )


init_db()


@dataclass
class ImageRecord:
    id: str
    prompt: str
    source_prompt: str
    aspect_ratio: float
    tile_span: int
    created_at: float
    url: str
    liked: bool = False
    persistent: bool = False


class LikePayload(BaseModel):
    liked: bool


class LocalImageGenerator:
    def __init__(self) -> None:
        self._pipeline = None
        self._torch = None
        self._mode: Literal["diffusers", "procedural"] = "procedural"
        self._device = "cpu"
        self._model_id = os.getenv("IMAGINE_MODEL_ID")
        self._image_size = int(os.getenv("IMAGINE_IMAGE_SIZE", "1024"))
        self._force_procedural = os.getenv("IMAGINE_FORCE_PROCEDURAL", "0") == "1"
        self._lock = Lock()
        self._is_loading = False
        self._last_error = ""

    def _resolve_model_id(self) -> str:
        if self._model_id:
            return self._model_id
        return "stabilityai/sdxl-turbo"

    def _resolve_load_target(self, model_id: str) -> str:
        lowered = model_id.lower()
        if lowered == "black-forest-labs/flux.2-klein-4b-nvfp4":
            print(
                "Requested NVFP4 checkpoint does not ship a Diffusers model_index.json; "
                "loading black-forest-labs/FLUX.2-klein-4B instead."
            )
            return "black-forest-labs/FLUX.2-klein-4B"
        return model_id

    def _load_pipeline(self) -> None:
        if self._pipeline is not None:
            return
        if self._force_procedural:
            self._mode = "procedural"
            self._last_error = "Procedural mode forced by IMAGINE_FORCE_PROCEDURAL=1."
            return

        model_id = self._resolve_model_id()
        load_target = self._resolve_load_target(model_id)
        try:
            self._is_loading = True
            self._last_error = ""
            import torch  # type: ignore
            from diffusers import AutoPipelineForText2Image, Flux2KleinPipeline  # type: ignore

            self._torch = torch
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            if "flux.2-klein" in load_target.lower():
                if self._device != "cuda":
                    raise RuntimeError("FLUX.2 klein is configured for CUDA execution")
                pipeline = Flux2KleinPipeline.from_pretrained(
                    load_target,
                    torch_dtype=torch.bfloat16,
                )
                pipeline.enable_model_cpu_offload()
            elif load_target.lower() == "stabilityai/sdxl-turbo":
                if self._device != "cuda":
                    raise RuntimeError("sdxl-turbo is configured for CUDA execution")
                pipeline = AutoPipelineForText2Image.from_pretrained(
                    load_target,
                    torch_dtype=torch.float16,
                    variant="fp16",
                )
                pipeline = pipeline.to("cuda")
            else:
                dtype = torch.float16 if self._device == "cuda" else torch.float32
                pipeline = AutoPipelineForText2Image.from_pretrained(
                    load_target,
                    torch_dtype=dtype,
                    safety_checker=None,
                )
                if self._device == "cuda":
                    pipeline = pipeline.to("cuda")
                else:
                    pipeline.enable_attention_slicing()
            pipeline.set_progress_bar_config(disable=True)
            self._pipeline = pipeline
            self._mode = "diffusers"
            self._model_id = model_id
        except Exception as exc:
            print(f"Falling back to procedural generator: {exc}")
            self._pipeline = None
            self._mode = "procedural"
            self._model_id = model_id
            self._last_error = (
                f"Local model failed and procedural fallback is active: {exc}"
            )
        finally:
            self._is_loading = False

    def warmup_async(self) -> None:
        if self._force_procedural or self._pipeline is not None or self._is_loading:
            return
        self._is_loading = True
        Thread(target=self._warmup_target, daemon=True).start()

    def _warmup_target(self) -> None:
        with self._lock:
            self._load_pipeline()

    def status(self) -> dict[str, object]:
        if self._pipeline is None and not self._last_error and not self._force_procedural:
            mode = "diffusers"
        else:
            mode = self._mode
        return {
            "status": "ok",
            "model": self._resolve_model_id(),
            "mode": mode,
            "loading": self._is_loading,
            "last_error": self._last_error,
        }

    def generate(self, prompts: list[str], size: int = 512) -> list[Image.Image]:
        with self._lock:
            self._load_pipeline()
            if self._mode == "diffusers" and self._pipeline is not None:
                return self._generate_with_diffusers(prompts, size)
            return [self._generate_procedural(prompt, size) for prompt in prompts]

    def _generate_with_diffusers(self, prompts: list[str], size: int) -> list[Image.Image]:
        if "flux.2-klein" in (self._model_id or "").lower():
            return self._generate_with_flux_klein(prompts)
        if (self._model_id or "").lower() == "stabilityai/sdxl-turbo":
            return self._generate_with_sdxl_turbo(prompts)

        model_name = (self._model_id or "").lower()
        turbo = "turbo" in model_name
        steps = 3 if turbo else 10
        guidance = 0.0 if turbo else 7.0
        generators = []
        if self._torch is not None:
            for _ in prompts:
                seed = random.randint(0, 2**31 - 1)
                generators.append(
                    self._torch.Generator(device=self._device).manual_seed(seed)
                )
        result = self._pipeline(
            prompts,
            num_inference_steps=steps,
            guidance_scale=guidance,
            width=size,
            height=size,
            generator=generators if generators else None,
        )
        return result.images

    def _generate_with_sdxl_turbo(self, prompts: list[str]) -> list[Image.Image]:
        images: list[Image.Image] = []
        for prompt in prompts:
            result = self._pipeline(
                prompt=f"{prompt}, no humans, no faces, no portraits",
                negative_prompt=DISCOVERY_NEGATIVE,
                num_inference_steps=1,
                guidance_scale=0.0,
            )
            images.append(result.images[0])
        return images

    def _generate_with_flux_klein(self, prompts: list[str]) -> list[Image.Image]:
        images: list[Image.Image] = []
        target_size = self._image_size
        for prompt in prompts:
            seed = random.randint(0, 2**31 - 1)
            generator = self._torch.Generator(device="cuda").manual_seed(seed)
            result = self._pipeline(
                prompt=prompt,
                height=target_size,
                width=target_size,
                guidance_scale=1.0,
                num_inference_steps=4,
                generator=generator,
            )
            images.append(result.images[0])
        return images

    def _generate_procedural(self, prompt: str, size: int) -> Image.Image:
        seed = int(hashlib.sha256(prompt.encode("utf-8")).hexdigest(), 16) % (2**32)
        rng = random.Random(seed + random.randint(0, 999_999))
        palette = [
            (11, 15, 25),
            (20, 40, 66),
            (215, 109, 52),
            (255, 203, 119),
            (107, 180, 255),
            (238, 241, 245),
        ]
        base = Image.new("RGB", (size, size), palette[0])
        draw = ImageDraw.Draw(base, "RGBA")

        for _ in range(28):
            color = rng.choice(palette)
            alpha = rng.randint(35, 120)
            x0 = rng.randint(-size // 4, size)
            y0 = rng.randint(-size // 4, size)
            x1 = x0 + rng.randint(size // 6, size)
            y1 = y0 + rng.randint(size // 6, size)
            draw.ellipse((x0, y0, x1, y1), fill=(*color, alpha))

        for idx, word in enumerate(prompt.split()[:4]):
            band_color = palette[(idx + 2) % len(palette)]
            top = rng.randint(0, size - 120)
            draw.rounded_rectangle(
                (rng.randint(-20, 40), top, size - rng.randint(-20, 40), top + rng.randint(70, 130)),
                radius=32,
                fill=(*band_color, 55),
            )
            draw.text((30, top + 24), word[:18], fill=(255, 255, 255, 120))

        base = base.filter(ImageFilter.GaussianBlur(radius=12))
        overlay = ImageDraw.Draw(base, "RGBA")
        overlay.rounded_rectangle((24, 24, size - 24, size - 24), radius=40, outline=(255, 255, 255, 48), width=2)
        caption = "\n".join(textwrap.wrap(prompt, width=18)[:3])
        overlay.text((34, size - 140), caption, fill=(255, 255, 255, 200))
        return base


generator = LocalImageGenerator()
session_index: dict[str, ImageRecord] = {}

PROMPT_STYLES = [
    "cinematic key art",
    "editorial photograph",
    "analog film still",
    "surreal digital painting",
    "high contrast concept art",
    "premium magazine cover lighting",
]

ASPECT_RATIOS = [0.72, 0.82, 1.0, 1.22, 1.38]
TILE_SPANS = [18, 20, 22, 24, 26, 30]
DISCOVERY_ADJECTIVES = [
    "obsidian",
    "luminous",
    "glacial",
    "hollow",
    "weathered",
    "neon",
    "silent",
    "fractured",
    "velvet",
    "volcanic",
    "crystalline",
    "submerged",
    "monolithic",
    "ashen",
    "silvered",
    "iridescent",
    "echoing",
    "endless",
]
DISCOVERY_NOUNS = [
    "desert",
    "monolith",
    "archive",
    "cavern",
    "observatory",
    "greenhouse",
    "reef",
    "tower",
    "ocean",
    "dune field",
    "temple",
    "artifact",
    "spacecraft",
    "library",
    "void",
    "mineral plain",
    "ice chamber",
    "storm horizon",
    "salt basin",
    "glass structure",
]
DISCOVERY_LOCATIONS = [
    "beneath a synthetic eclipse",
    "inside black water",
    "under dim moonlight",
    "in a fog basin",
    "above a mirror lake",
    "wrapped in cold mist",
    "lit by a distant orange sun",
    "surrounded by drifting ash",
    "at the edge of a storm front",
    "under a starless sky",
    "inside a sealed chamber",
    "beyond a glowing horizon",
]
DISCOVERY_MEDIA = [
    "cinematic still",
    "editorial photograph",
    "architectural study",
    "macro photograph",
    "surreal landscape",
    "high contrast nocturne",
    "minimal still life",
    "atmospheric frame",
]
DISCOVERY_STYLES = [
    "deep shadows",
    "soft grain",
    "crisp detail",
    "subtle haze",
    "dark background",
    "luminous highlights",
    "restrained palette",
    "premium texture",
]
DISCOVERY_NEGATIVE = (
    "human, humans, person, people, face, faces, portrait, portraits, selfie, head, body, anatomy, "
    "man, woman, child, hands, skin, eyes, nose, mouth, crowd, pedestrian, traveler, astronaut, "
    "cyclist, rider, skater, standing figure, sitting figure, character"
)


def make_prompt_variants(prompt: str, limit: int) -> list[str]:
    styles = random.sample(PROMPT_STYLES, k=min(limit, len(PROMPT_STYLES)))
    variants = [f"{prompt}, {style}" for style in styles]
    while len(variants) < limit:
        variants.append(f"{prompt}, {random.choice(PROMPT_STYLES)}")
    return variants


def make_discovery_prompts(limit: int) -> list[str]:
    prompts: list[str] = []
    for _ in range(limit):
        adjective_a = random.choice(DISCOVERY_ADJECTIVES)
        adjective_b = random.choice(
            [item for item in DISCOVERY_ADJECTIVES if item != adjective_a]
        )
        noun = random.choice(DISCOVERY_NOUNS)
        location = random.choice(DISCOVERY_LOCATIONS)
        medium = random.choice(DISCOVERY_MEDIA)
        style_a = random.choice(DISCOVERY_STYLES)
        style_b = random.choice([item for item in DISCOVERY_STYLES if item != style_a])
        variation = uuid.uuid4().hex[:10]
        prompts.append(
            f"{adjective_a} {adjective_b} {noun} {location}, {medium}, {style_a}, {style_b}, no humans, no faces, variation {variation}"
        )
    return prompts


def save_generated(images: list[Image.Image], prompts: list[str], source_prompt: str) -> list[ImageRecord]:
    items: list[ImageRecord] = []
    for image, prompt in zip(images, prompts, strict=True):
        image_id = uuid.uuid4().hex
        file_name = f"{image_id}.png"
        output_path = SESSION_DIR / file_name
        image.save(output_path, format="PNG", optimize=True)
        record = ImageRecord(
            id=image_id,
            prompt=prompt,
            source_prompt=source_prompt,
            aspect_ratio=random.choice(ASPECT_RATIOS),
            tile_span=random.choice(TILE_SPANS),
            created_at=time.time(),
            url=f"/media/session/{file_name}",
        )
        session_index[image_id] = record
        items.append(record)
    return items


def persist_like(record: ImageRecord) -> ImageRecord:
    source_name = Path(record.url).name
    source_path = SESSION_DIR / source_name
    target_name = f"{record.id}.png"
    target_path = LIKED_DIR / target_name
    if source_path.exists():
        shutil.copy2(source_path, target_path)
    elif not target_path.exists():
        raise HTTPException(status_code=404, detail="Image file not found")

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO liked_images (id, prompt, source_prompt, aspect_ratio, created_at, file_name)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                prompt = excluded.prompt,
                source_prompt = excluded.source_prompt,
                aspect_ratio = excluded.aspect_ratio,
                created_at = excluded.created_at,
                file_name = excluded.file_name
            """,
            (record.id, record.prompt, record.source_prompt, record.aspect_ratio, record.created_at, target_name),
        )

    record.url = f"/media/liked/{target_name}"
    record.liked = True
    record.persistent = True
    session_index[record.id] = record
    return record


def remove_like(image_id: str) -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM liked_images WHERE id = ?", (image_id,))
    liked_file = LIKED_DIR / f"{image_id}.png"
    if liked_file.exists():
        liked_file.unlink()

    existing = session_index.get(image_id)
    if existing:
        existing.liked = False
        existing.persistent = False
        existing.url = f"/media/session/{image_id}.png"


def get_liked_records() -> list[ImageRecord]:
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            """
            SELECT id, prompt, source_prompt, aspect_ratio, created_at, file_name
            FROM liked_images
            ORDER BY created_at DESC
            """
        ).fetchall()

    results: list[ImageRecord] = []
    for row in rows:
        record = ImageRecord(
            id=row[0],
            prompt=row[1],
            source_prompt=row[2],
            aspect_ratio=row[3],
            tile_span=random.choice(TILE_SPANS),
            created_at=row[4],
            url=f"/media/liked/{row[5]}",
            liked=True,
            persistent=True,
        )
        session_index[record.id] = record
        results.append(record)
    return results


app = FastAPI(title="Imagine API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/media", StaticFiles(directory=DATA_DIR), name="media")


@app.get("/api/health")
def health() -> dict[str, str]:
    return generator.status()


@app.on_event("startup")
def warmup_model() -> None:
    generator.warmup_async()


@app.get("/api/feed")
def feed(limit: int = 8, prompt: str = "") -> dict[str, object]:
    safe_limit = 1
    active_prompt = prompt.strip()
    prompts = make_prompt_variants(active_prompt, safe_limit) if active_prompt else make_discovery_prompts(safe_limit)
    images = generator.generate(prompts)
    items = save_generated(images, prompts, active_prompt or "discover")
    return {
        "items": [asdict(item) for item in items],
        "mode": "prompt" if active_prompt else "discover",
        "sourcePrompt": active_prompt,
    }


@app.get("/api/liked")
def liked() -> dict[str, object]:
    return {"items": [asdict(item) for item in get_liked_records()]}


@app.post("/api/images/{image_id}/like")
def like_image(image_id: str, payload: LikePayload) -> dict[str, object]:
    record = session_index.get(image_id)
    if not record and payload.liked:
        raise HTTPException(status_code=404, detail="Image not found in session")

    if payload.liked and record:
        updated = persist_like(record)
        return {"item": asdict(updated)}

    remove_like(image_id)
    existing = session_index.get(image_id)
    if existing:
        return {"item": asdict(existing)}
    return {"item": {"id": image_id, "liked": False, "persistent": False}}
