"""Local PI-RADS image trial with a held-out reference for examples."""

import base64
import binascii
import json
import re
import time
from io import BytesIO

import httpx
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError

from radiology_rag.chat import BusyError

MODEL = "medgemma2:e4b"
MAX_UPLOAD_BYTES = 4 * 1024 * 1024
MAX_REQUEST_BYTES = 6 * 1024 * 1024
CATEGORIES = ("1", "2", "3", "4", "5")
PROMPT = (
    "Prueba de investigación de RM prostática. Estima la categoría PI-RADS global 1 a 5 "
    "del hallazgo dominante visible en las imágenes aportadas. Usa únicamente lo visible "
    "y los rótulos de modalidad. Examina todos los montajes en orden. Las filas representan T2 "
    "axial, ADC y DWI de b alto. Cada columna muestra el mismo plano de la cuadrícula T2 "
    "y el número de corte permite seguir el mismo estudio entre los montajes. "
    "Distingue zona periférica y de transición cuando sea posible. No inventes secuencias, "
    "medidas ni hallazgos, ni extrapoles a cortes ausentes. Si falta información para "
    "asignar una categoría, devuelve '?'. En reason, da en español el número de corte y "
    "la secuencia donde ves el hallazgo determinante, o explica qué evidencia falta. "
    "No recomiendes manejo."
)
SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "category": {"type": "string", "enum": [*CATEGORIES, "?"]},
        "reason": {"type": "string", "minLength": 1, "maxLength": 300},
    },
    "required": ["category", "reason"],
}


class ImageTrialError(ValueError):
    """Local model failed to provide a usable prediction."""


def _case_paths(root, case_id, slice_count, columns):
    return [root / "output/picai-previews" / f"{case_id}-full-block{index}.png"
            for index in range(1, (slice_count + columns - 1) // columns + 1)]


def _cases(root):
    manifest = root / "data/raw/picai/selected/sample_manifest.json"
    preprocessed = root / "output/picai-previews/preprocessed.json"
    if not manifest.is_file() or not preprocessed.is_file():
        return []
    prepared = json.loads(preprocessed.read_text(encoding="utf-8"))
    layout = prepared.get("layout")
    if not layout:
        return []
    cases = []
    for case in json.loads(manifest.read_text(encoding="utf-8"))["cases"]:
        case_id = case["case_id"]
        if not re.fullmatch(r"\d+_\d+", case_id) or case_id not in prepared["cases"]:
            continue
        info = prepared["cases"][case_id]
        slice_count = len(info["t2_slice_positions"])
        paths = _case_paths(root, case_id, slice_count, layout["columns"])
        if paths and info["files"] == [path.name for path in paths] and all(
            path.is_file() for path in paths
        ):
            cases.append({**case, "paths": paths, "slice_count": slice_count,
                          "slice_numbers": info["t2_slice_positions"], "layout": layout})
    return cases


def image_cases(root):
    return {"cases": [{"id": case["case_id"],
                      "previews": [f"/picai-preview/{path.name}" for path in case["paths"]],
                      "slice_count": case["slice_count"], "slice_numbers": case["slice_numbers"],
                      "layout": case["layout"]}
                      for case in _cases(root)],
            "max_upload_bytes": MAX_UPLOAD_BYTES}


def image_case_path(root, identifier):
    for case in _cases(root):
        for path in case["paths"]:
            if path.stem == identifier:
                return path
    raise FileNotFoundError("No hay una imagen local para ese caso.")


def _upload_image(images):
    if not isinstance(images, list) or not 1 <= len(images) <= 3:
        raise ValueError("Selecciona entre una y tres imágenes.")
    decoded_bytes = 0
    decoded = []
    for data in images:
        try:
            if not isinstance(data, str):
                raise ValueError("Imagen no válida.")
            raw = base64.b64decode(data, validate=True)
            decoded_bytes += len(raw)
            if decoded_bytes > MAX_UPLOAD_BYTES:
                raise ValueError("Las imágenes superan 4 MiB en total.")
            with Image.open(BytesIO(raw), formats=("PNG", "JPEG", "WEBP")) as img:
                if img.width * img.height > 18_000_000:
                    raise ValueError("La resolución de la imagen es demasiado alta.")
                image = ImageOps.exif_transpose(img).convert("RGB")
                image.thumbnail((852, 852), Image.Resampling.LANCZOS)
                decoded.append(image)
        except (binascii.Error, UnidentifiedImageError, OSError, Image.DecompressionBombError):
            raise ValueError("Usa imágenes PNG, JPEG o WebP válidas.") from None
    if len(decoded) == 1:
        canvas = decoded[0]
    else:
        canvas = Image.new("RGB", (852, 320), "#0e1917")
        draw = ImageDraw.Draw(canvas)
        size = canvas.width // len(decoded)
        for index, image in enumerate(decoded):
            image.thumbnail((size - 8, 290), Image.Resampling.LANCZOS)
            x = index * size
            draw.text((x + 8, 6), f"Imagen {index + 1}", fill="#f3f6f5")
            canvas.paste(image, (x + (size - image.width) // 2, 24))
    out = BytesIO()
    canvas.save(out, "PNG")
    return out.getvalue()


def _predict(client, images, indexed):
    if indexed:
        text = "Estima la categoría PI-RADS a partir de estos montajes PI-CAI."
    else:
        text = "Estima la categoría PI-RADS a partir de las imágenes aportadas."
    context_tokens = 4096 if indexed else 2048
    started = time.monotonic()
    try:
        response = client.post("/api/chat", json={
            "model": MODEL, "stream": False, "think": False, "keep_alive": 0,
            "format": SCHEMA,
            "messages": [
                {"role": "system", "content": PROMPT},
                {"role": "user", "content": text,
                 "images": [base64.b64encode(image).decode("ascii") for image in images]},
            ],
            "options": {"num_ctx": context_tokens, "num_gpu": 16, "num_batch": 32, "num_thread": 4,
                        "num_predict": 192, "temperature": 0, "seed": 42},
        }).raise_for_status().json()
        answer = json.loads(response["message"]["content"])
        if (response.get("done_reason") != "stop" or not isinstance(answer, dict)
                or answer.get("category") not in (*CATEGORIES, "?")
                or not isinstance(answer.get("reason"), str) or not answer["reason"].strip()):
            raise ValueError("Respuesta estructurada incompleta.")
    except (httpx.HTTPError, KeyError, TypeError, ValueError) as error:
        raise ImageTrialError("MedGemma no completó la inferencia de imagen.") from error
    return {
        "category": answer["category"] if answer["category"] != "?" else None,
        "reason": answer["reason"].strip(), "seconds": time.monotonic() - started,
    }


def run_image_trial(engine, payload):
    if not engine.settings.is_local:
        raise ValueError("La prueba de imágenes requiere Ollama local.")
    case_id = payload.get("case_id")
    if case_id is not None:
        case = next((case for case in _cases(engine.root) if case["case_id"] == case_id), None)
        if case is None:
            raise ValueError("Elige un caso PI-CAI disponible.")
        images = [path.read_bytes() for path in case["paths"]]
        reference = case["lesion_PIRADS"]
        source = "PI-CAI · etiqueta por lesión"
    else:
        reference = payload.get("reference")
        if reference is not None and reference not in CATEGORIES:
            raise ValueError("Selecciona una categoría de referencia entre 1 y 5.")
        images = [_upload_image(payload.get("images"))]
        source = "Etiqueta introducida" if reference else None
    if not engine._lock.acquire(blocking=False):
        raise BusyError("Ya hay una consulta o evaluación en curso.")
    try:
        engine.release_encoder()
        engine._phase = "generating"
        with httpx.Client(
            base_url=engine.settings.base_url, timeout=240, trust_env=False,
        ) as client:
            result = _predict(client, images, indexed=case_id is not None)
    finally:
        engine._phase = "ready"
        engine._lock.release()
    return {**result, "model": MODEL, "reference": reference, "reference_source": source}
