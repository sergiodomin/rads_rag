"""Register, crop and render the four local PI-CAI demonstration studies."""

import gzip
import hashlib
import json
import re
import struct
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data/raw/picai/selected"
PREVIEWS = ROOT / "output/picai-previews"
TYPES = {"MET_FLOAT": "f4", "MET_DOUBLE": "f8", "MET_SHORT": "i2",
         "MET_USHORT": "u2", "MET_INT": "i4", "MET_UINT": "u4", "MET_UCHAR": "u1"}
SEQUENCES = (("t2w", "T2 axial"), ("adc", "ADC"), ("hbv", "DWI alto b"))
TILE_SIZE = 224
TILE_PIXELS = TILE_SIZE - 24
TILE_LEFT = 12
TILE_TOP = 21
BLOCK_COLUMNS = 3
CROP_MARGIN_MM = 10


def volume(path):
    with path.open("rb") as stream:
        header = {}
        for line in stream:
            key, _, value = line.decode("ascii").strip().partition(" = ")
            header[key] = value
            if key == "ElementDataFile":
                break
        if header.get("ElementDataFile") != "LOCAL" or header.get("NDims") != "3":
            raise ValueError(f"Formato MetaImage fuera del subconjunto PI-CAI: {path.name}")
        payload = stream.read()
    if header["CompressedData"] == "True":
        payload = zlib.decompress(payload)
    endian = ">" if header["BinaryDataByteOrderMSB"] == "True" else "<"
    dimensions = tuple(map(int, header["DimSize"].split()))
    voxels = np.frombuffer(payload, dtype=endian + TYPES[header["ElementType"]])
    direction = np.fromstring(header["TransformMatrix"], sep=" ").reshape(3, 3).T
    spacing = np.fromstring(header["ElementSpacing"], sep=" ")
    origin = np.fromstring(header["Offset"], sep=" ")
    return voxels.reshape(dimensions[::-1]), origin, direction * spacing


def prostate_bounds(case, reference):
    """Read the pinned uint8 NIfTI gland mask and verify its physical T2 grid."""
    data, origin, transform = reference
    entry = case["prostate_mask"]
    payload = (SAMPLE / entry["path"]).read_bytes()
    if hashlib.sha256(payload).hexdigest() != entry["sha256"]:
        raise ValueError("La máscara de próstata no coincide con su suma de verificación.")
    raw = gzip.decompress(payload)
    if (raw[344:348] != b"n+1\x00" or struct.unpack_from("<h", raw, 70)[0] != 2
            or struct.unpack_from("<h", raw, 252)[0] <= 0):
        raise ValueError("La máscara PI-CAI debe ser NIfTI uint8 con qform.")
    shape = struct.unpack_from("<3h", raw, 42)[::-1]
    handedness, *spacing = struct.unpack_from("<4f", raw, 76)
    b, c, d = struct.unpack_from("<3f", raw, 256)
    a = np.sqrt(max(0, 1 - b*b - c*c - d*d))
    spacing[2] *= -1 if handedness < 0 else 1
    ras_to_lps = np.diag([-1, -1, 1])
    mask_transform = ras_to_lps @ Rotation.from_quat([b, c, d, a]).as_matrix() @ np.diag(spacing)
    mask_origin = ras_to_lps @ np.array(struct.unpack_from("<3f", raw, 268))
    if (shape != data.shape or not np.allclose(mask_origin, origin, atol=0.1)
            or not np.allclose(mask_transform, transform, atol=1e-4)):
        raise ValueError("La máscara prostática no está en la cuadrícula del T2.")
    offset = int(struct.unpack_from("<f", raw, 108)[0])
    voxels = np.frombuffer(raw, dtype=np.uint8, offset=offset).reshape(shape)
    coordinates = np.nonzero(voxels)[::-1]
    if not coordinates[0].size:
        raise ValueError("La máscara prostática está vacía.")
    first = np.array([axis.min() for axis in coordinates])
    last = np.array([axis.max() for axis in coordinates])
    axial_planes = np.flatnonzero(voxels.any(axis=(1, 2)))
    return first, last, axial_planes


def points_on_grid(x, y, z):
    return np.stack(np.meshgrid(x, y, z, indexing="ij"), axis=0).reshape(3, -1)


def sample_points(series, points):
    data, origin, transform = series
    coordinates = np.linalg.solve(transform, points - origin[:, None])[::-1]
    return map_coordinates(data, coordinates, order=1, output=np.float32,
                           mode="constant", cval=np.nan, prefilter=False)


def mutual_information(left, right, ranges):
    valid = np.isfinite(left) & np.isfinite(right)
    if np.count_nonzero(valid) < 0.98 * len(left):
        return -1.0
    pair = [np.clip(values[valid], *bounds) for values, bounds in zip(
        (left, right), ranges, strict=True
    )]
    counts = np.histogram2d(*pair, bins=20, range=ranges)[0]
    joint = counts / counts.sum()
    independent = joint.sum(0)[None, :] * joint.sum(1)[:, None]
    nonzero = joint > 0
    return float((joint[nonzero] * np.log(joint[nonzero] / independent[nonzero])).sum())


def diffusion_shift(reference, adc, first, last):
    """Refine the metadata alignment with a bounded in-plane translation."""
    data, origin, transform = reference
    spacing = np.linalg.norm(transform, axis=0)
    direction = transform / spacing
    margin = np.ceil(6 / spacing).astype(int)
    strides = np.maximum(1, np.rint(np.array([2, 2, 3]) / spacing).astype(int))
    start = np.maximum(first - margin, 0)
    end = np.minimum(last + margin + 1, data.shape[::-1])
    grid = points_on_grid(*(np.arange(lo, hi, step) for lo, hi, step in zip(
        start, end, strides, strict=True
    )))
    fixed = data[tuple(grid[::-1])]
    world = origin[:, None] + transform @ grid
    initial = sample_points(adc, world)
    finite = np.isfinite(initial)
    if np.count_nonzero(finite) < 0.98 * len(fixed):
        return np.zeros(3), {"xy_mm": [0.0, 0.0], "adjusted": False, "reason": "coverage"}
    ranges = [np.percentile(values[finite], [2, 98]) for values in (fixed, initial)]
    if any(hi <= lo for lo, hi in ranges):
        return np.zeros(3), {"xy_mm": [0.0, 0.0], "adjusted": False, "reason": "contrast"}
    before = mutual_information(fixed, initial, ranges)
    best_score, best_xy = before, (0.0, 0.0)
    for x in (-4.0, -2.0, 0.0, 2.0, 4.0):
        for y in (-4.0, -2.0, 0.0, 2.0, 4.0):
            if x == 0 and y == 0:
                continue
            shift = direction[:, :2] @ [x, y]
            score = mutual_information(fixed, sample_points(adc, world + shift[:, None]), ranges)
            if score > best_score:
                best_score, best_xy = score, (x, y)
    accepted = bool(best_score - before >= 0.015)
    xy = best_xy if accepted else (0.0, 0.0)
    return direction[:, :2] @ xy, {
        "xy_mm": list(xy), "adjusted": accepted, "mi_before": before,
        "mi_after": best_score if accepted else before,
    }


def display_tiles(values):
    finite = np.isfinite(values)
    if not finite.any():
        return np.zeros(values.shape, dtype=np.uint8)
    low, high = np.percentile(values[finite], [1, 99])
    scaled = (values - low) * (255 / max(high - low, 1e-8))
    return np.nan_to_num(scaled, nan=0).clip(0, 255).astype(np.uint8)


def render_block(tiles, indices, offset):
    output = Image.new("RGB", (TILE_SIZE * len(indices), TILE_SIZE * 3), "#0e1917")
    draw = ImageDraw.Draw(output)
    for row, (sequence, name) in enumerate(SEQUENCES):
        for col, index in enumerate(indices):
            x, y = col * TILE_SIZE, row * TILE_SIZE
            draw.text((x + 10, y + 5), f"{name} | corte {index + 1}", fill="#f3f6f5")
            tile = Image.fromarray(tiles[sequence][offset + col])
            output.paste(tile, (x + TILE_LEFT, y + TILE_TOP))
    return output


def preprocess(case):
    series = {row["sequence"]: volume(SAMPLE / row["path"]) for row in case["files"]}
    _, origin, transform = series["t2w"]
    first, last, indices = prostate_bounds(case, series["t2w"])
    spacing = np.linalg.norm(transform, axis=0)
    center = (first + last) / 2
    slice_count = len(indices)
    field_mm = max((last[:2] - first[:2] + 1) * spacing[:2]) + 2 * CROP_MARGIN_MM
    axis_mm = np.linspace(-field_mm / 2, field_mm / 2, TILE_PIXELS)
    xyz = points_on_grid(center[0] + axis_mm / spacing[0],
                         center[1] + axis_mm / spacing[1], indices)
    points = origin[:, None] + transform @ xyz
    shift, alignment = diffusion_shift(series["t2w"], series["adc"], first, last)
    tiles, coverage = {}, {}
    for sequence, _ in SEQUENCES:
        sample = sample_points(series[sequence],
                               points if sequence == "t2w" else points + shift[:, None])
        coverage[sequence] = round(float(np.isfinite(sample).mean()), 4)
        if coverage[sequence] < 0.95:
            raise ValueError(f"Cobertura insuficiente en {sequence} para el recorte común.")
        values = sample.reshape(TILE_PIXELS, TILE_PIXELS, slice_count).transpose(2, 1, 0)
        tiles[sequence] = display_tiles(values)
    blocks = [render_block(tiles, indices[offset:offset + BLOCK_COLUMNS], offset)
              for offset in range(0, slice_count, BLOCK_COLUMNS)]
    return blocks, {"t2_slice_positions": [int(index) + 1 for index in indices],
                    "field_mm": round(field_mm, 2), "coverage": coverage,
                    "diffusion_alignment": alignment}


def main():
    manifest = json.loads((SAMPLE / "sample_manifest.json").read_text(encoding="utf-8"))
    PREVIEWS.mkdir(parents=True, exist_ok=True)
    cases = {}
    for case in manifest["cases"]:
        case_id = case["case_id"]
        if not re.fullmatch(r"\d+_\d+", case_id):
            raise ValueError("Identificador de muestra no válido.")
        blocks, metadata = preprocess(case)
        filenames = []
        for index, block in enumerate(blocks, 1):
            filename = f"{case_id}-full-block{index}.png"
            temp = PREVIEWS / f"{filename}.tmp"
            block.save(temp, format="PNG", optimize=True)
            temp.replace(PREVIEWS / filename)
            filenames.append(filename)
        cases[case_id] = {"files": filenames, **metadata}
        print(case_id, metadata, flush=True)
    temp = PREVIEWS / "preprocessed.tmp"
    layout = {"tile": TILE_SIZE, "pixels": TILE_PIXELS, "left": TILE_LEFT,
              "top": TILE_TOP, "columns": BLOCK_COLUMNS}
    temp.write_text(json.dumps({"cases": cases, "layout": layout}, indent=2) + "\n",
                    encoding="utf-8")
    temp.replace(PREVIEWS / "preprocessed.json")


if __name__ == "__main__":
    main()
