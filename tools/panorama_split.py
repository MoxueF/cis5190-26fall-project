"""Convert full-sphere equirectangular panoramas into perspective photos.

Run this file in VS Code to use the configuration below, or from the repository:
    python tools/panorama_split.py
    python tools/panorama_split.py --views 8 --pitches -15 0 15 --fov 75
    python tools/panorama_split.py --yaws 0 60 180 --pitches 0 --size 1280 720

Input may be one image or a folder of images (subfolders are scanned recursively,
but symlinked folders are not followed).
Each source writes its images and manifest.csv to OUTPUT/<filename-stem>/.
For example, B05-M.JPG becomes panorama-views/B05-M/; time suffixes are preserved.
Manifest view paths are relative to the folder containing that manifest.

Incremental runs:
- Only complete outputs with matching source SHA-256 and settings are skipped.
  Legacy or changed outputs require a new --output directory.
- --limit counts only sources that still need processing.
- Unfinished ".partial-*" folders left by a killed run are removed at startup,
  so do not run two batches into the same output folder at the same time.

Angle conventions:
- Yaw 0 faces the panorama's center; positive yaw turns right.
- Positive pitch looks up.
- These are viewing angles, not GPS coordinates or compass bearings.

Source panoramas must be upright; a 2:1 size alone does not prove the projection.
Keep all views from one source in the same training/validation/test split.
"""

import argparse
import csv
import hashlib
import json
import math
import shutil
import sys
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

import numpy as np
from PIL import Image

# Defaults used when running this file directly (e.g. VS Code's Run button).
PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = PROJECT_ROOT / "data" / "kaede" / "panorama-raw"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "panorama-views"
SUPPORTED_INPUT_SIZES = {(7776, 3888), (15520, 7760)}  # 30MP and 120MP
# Keep a finite decoder limit; do not globally disable decompression-bomb checks.
MAX_SOURCE_PIXELS = 160_000_000
Image.MAX_IMAGE_PIXELS = MAX_SOURCE_PIXELS
PIPELINE_VERSION = 2

DIRECTION_COUNT = 8
YAW_ANGLES_DEG = [
    direction_index * 360 / DIRECTION_COUNT
    for direction_index in range(DIRECTION_COUNT)
]
PITCH_ANGLES_DEG = [-15, 0, 15]
HORIZONTAL_FOV_DEG = 75
OUTPUT_SIZE = (1024, 1024)  # (width, height)
JPEG_QUALITY = 95
SUPERSAMPLE = 2  # Project at 2x resolution, then reduce with Lanczos.

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
# Reuse source coordinate maps across images only if they fit in this budget.
MAX_MAP_CACHE_BYTES = 256 * 1024**2
# Views are written to OUTPUT/.partial-<stem>-xxxx/ and renamed when complete.
PARTIAL_DIR_PREFIX = ".partial-"
MANIFEST_COLUMNS = [
    "source_image",
    "view_image",
    "yaw_deg",
    "pitch_deg",
    "hfov_deg",
    "width",
    "height",
    "jpeg_quality",
    "source_width",
    "source_height",
    "source_sha256",
    "supersample",
]


def build_camera_rays(
    output_size: tuple[int, int], horizontal_fov_deg: float
) -> np.ndarray:
    """Return an (H, W, 3) array with the unrotated ray through each pixel center.

    Camera axes: x right, y up, z forward. The image plane sits at z = 1.
    """
    output_width, output_height = output_size
    plane_half_width = np.tan(np.deg2rad(horizontal_fov_deg) / 2)
    plane_half_height = plane_half_width * output_height / output_width

    pixel_centers_x = np.arange(output_width) + 0.5
    pixel_centers_y = np.arange(output_height) + 0.5
    plane_x = (2 * pixel_centers_x / output_width - 1) * plane_half_width
    # Image rows grow downward, while the camera's y axis points up.
    plane_y = (1 - 2 * pixel_centers_y / output_height) * plane_half_height

    camera_x, camera_y = np.meshgrid(plane_x, plane_y)
    camera_z = np.ones_like(camera_x)
    # Stack the components so each pixel holds one (x, y, z) row vector.
    return np.stack([camera_x, camera_y, camera_z], axis=-1)


def rotation_matrix(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    """Return R = R_yaw @ R_pitch, mapping camera directions to the panorama frame.

    The columns of R are the camera's right, up, and forward axes in that frame.
    """
    yaw_rad, pitch_rad = np.deg2rad([yaw_deg, pitch_deg])
    yaw_sin, yaw_cos = np.sin(yaw_rad), np.cos(yaw_rad)
    pitch_sin, pitch_cos = np.sin(pitch_rad), np.cos(pitch_rad)

    yaw_matrix = np.array([[yaw_cos, 0, yaw_sin], [0, 1, 0], [-yaw_sin, 0, yaw_cos]])
    pitch_matrix = np.array(
        [[1, 0, 0], [0, pitch_cos, pitch_sin], [0, -pitch_sin, pitch_cos]]
    )
    # The rightmost matrix acts first. Pitching before yawing keeps the horizon
    # level for every yaw (no roll).
    return yaw_matrix @ pitch_matrix


def rotate_camera(
    camera_rays: np.ndarray, yaw_deg: float, pitch_deg: float
) -> np.ndarray:
    """Rotate (H, W, 3) camera rays into the panorama frame."""
    # Each ray is a row vector, so R @ c becomes c @ R.T.
    return camera_rays @ rotation_matrix(yaw_deg, pitch_deg).T


def directions_to_pixels(
    directions: np.ndarray, source_size: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Return source_u (columns) and source_v (rows) for each output pixel.

    Integer coordinates are pixel centers. Longitude 0 (+z) maps to
    source_u = (source_width - 1) / 2. Latitude +90 is clamped to the top row.
    """
    source_width, source_height = source_size
    # Split the (H, W, 3) array into three (H, W) component arrays.
    direction_x, direction_y, direction_z = np.moveaxis(directions, -1, 0)
    longitude_rad = np.arctan2(direction_x, direction_z)
    latitude_rad = np.arctan2(direction_y, np.hypot(direction_x, direction_z))

    # Longitude wraps around the 360-degree seam; latitude is clamped instead.
    source_u = ((longitude_rad / (2 * np.pi) + 0.5) * source_width - 0.5) % source_width
    source_v = np.clip(
        (0.5 - latitude_rad / np.pi) * source_height - 0.5, 0, source_height - 1
    )

    # float32 halves the memory and still gives subpixel precision here.
    return source_u.astype(np.float32), source_v.astype(np.float32)


def sample_bilinear(
    panorama_rgb: np.ndarray, source_u: np.ndarray, source_v: np.ndarray
) -> np.ndarray:
    """Blend four neighboring RGB pixels into one color per output pixel."""
    source_height, source_width, _ = panorama_rgb.shape
    source_v = np.clip(source_v, 0, source_height - 1)
    source_u_floor = np.floor(source_u)
    source_v_floor = np.floor(source_v)

    # Wrap both columns: float32 rounding can push source_u up to source_width.
    left_column = source_u_floor.astype(np.int32) % source_width
    right_column = (left_column + 1) % source_width
    top_row = source_v_floor.astype(np.int32)
    bottom_row = np.minimum(top_row + 1, source_height - 1)

    # The fractional offsets give the weights of the right and bottom neighbors.
    # float32 keeps the blend floating-point even for integer coordinates.
    right_weight = (source_u - source_u_floor).astype(np.float32, copy=False)
    bottom_weight = (source_v - source_v_floor).astype(np.float32, copy=False)
    # Add a channel axis so one weight applies to all three RGB channels.
    right_weight = right_weight[..., None]
    bottom_weight = bottom_weight[..., None]

    top_rgb = panorama_rgb[top_row, left_column] * (1 - right_weight)
    top_rgb += panorama_rgb[top_row, right_column] * right_weight
    bottom_rgb = panorama_rgb[bottom_row, left_column] * (1 - right_weight)
    bottom_rgb += panorama_rgb[bottom_row, right_column] * right_weight
    interpolated_rgb = top_rgb * (1 - bottom_weight) + bottom_rgb * bottom_weight

    # Round and clip in place to avoid extra full-size copies.
    np.rint(interpolated_rgb, out=interpolated_rgb)
    np.clip(interpolated_rgb, 0, 255, out=interpolated_rgb)
    return interpolated_rgb.astype(np.uint8)


def find_images(input_path: Path) -> list[Path]:
    """Return supported images in sorted order, including nested time folders."""
    if input_path.is_file():
        candidate_paths = [input_path]
    elif input_path.is_dir():
        candidate_paths = sorted(input_path.rglob("*"))
    else:
        raise ValueError(f"Input does not exist: {input_path}")

    source_paths = [
        source_path
        for source_path in candidate_paths
        if source_path.is_file()
        and source_path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    ]
    if not source_paths:
        raise ValueError(f"No supported image files found: {input_path}")
    return source_paths


def check_source_names(source_paths: list[Path]) -> None:
    """Require stems that are unique (ignoring case) and usable as folder names."""
    paths_by_stem: dict[str, Path] = {}
    for source_path in source_paths:
        # Folders starting with "." are reserved for unfinished output.
        if source_path.stem.startswith("."):
            raise ValueError(f"Source filenames must not start with '.': {source_path}")
        stem_key = source_path.stem.casefold()
        if stem_key in paths_by_stem:
            raise ValueError(
                "Source filenames must have unique stems, regardless of extension "
                f"or letter case: {paths_by_stem[stem_key]} and {source_path}"
            )
        paths_by_stem[stem_key] = source_path


def validate_images(source_paths: list[Path]) -> None:
    """Check every image header before any output is created."""
    for source_path in source_paths:
        with Image.open(source_path) as source_image:
            if source_image.size not in SUPPORTED_INPUT_SIZES:
                raise ValueError(
                    f"{source_path.name}: expected a supported full-sphere panorama "
                    f"{sorted(SUPPORTED_INPUT_SIZES)}, got {source_image.size}. "
                    "Keep phone photos and previews in a separate input folder."
                )
            # EXIF tag 274 is Orientation; 1 means the pixels are already upright.
            if source_image.getexif().get(274, 1) != 1:
                raise ValueError(
                    f"{source_path.name}: export an upright panorama "
                    "with EXIF orientation 1."
                )


def load_panorama(source_path: Path) -> np.ndarray:
    """Load one panorama as an RGB uint8 array."""
    with Image.open(source_path) as source_image:
        if source_image.mode == "RGB":
            # asarray avoids np.array's additional full-resolution copy.
            return np.asarray(source_image)
        with source_image.convert("RGB") as rgb_image:
            return np.asarray(rgb_image)


def source_fingerprint(source_path: Path, args: argparse.Namespace) -> dict:
    """Bind outputs to the actual original, not just its filename."""
    with source_path.open("rb") as source_file:
        digest = hashlib.file_digest(source_file, "sha256").hexdigest()
    with Image.open(source_path) as source_image:
        source_size = list(source_image.size)
    return {
        "pipeline_version": PIPELINE_VERSION,
        "source_sha256": digest,
        "source_size": source_size,
        "views": sorted([list(setting) for setting in view_settings(args)]),
        "supersample": args.supersample,
        "resampling": "bilinear_then_lanczos" if args.supersample > 1 else "bilinear",
    }


def output_matches(output_dir: Path, fingerprint: dict) -> bool:
    """Require matching provenance, manifest and every expected decodable view."""
    try:
        saved = json.loads((output_dir / "source.json").read_text(encoding="utf-8"))
        if saved != fingerprint:
            return False
        with (output_dir / "manifest.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        expected_settings = {tuple(setting) for setting in fingerprint["views"]}
        if len(rows) != len(expected_settings):
            return False
        if read_manifest_settings(output_dir / "manifest.csv") != expected_settings:
            return False
        filenames = {row["view_image"] for row in rows}
        if len(filenames) != len(rows):
            return False
        for row in rows:
            name = row["view_image"]
            if (
                Path(name).name != name
                or row["source_sha256"] != saved["source_sha256"]
            ):
                return False
            manifest_size = [int(row["source_width"]), int(row["source_height"])]
            if manifest_size != saved["source_size"]:
                return False
            if int(row["supersample"]) != saved["supersample"]:
                return False
            with Image.open(output_dir / name) as view:
                if view.size != (int(row["width"]), int(row["height"])):
                    return False
                view.load()
        return True
    except (OSError, KeyError, TypeError, ValueError):
        return False


def remove_partial_outputs(output_root: Path) -> None:
    """Delete unfinished folders left behind by a run that was killed mid-source."""
    if not output_root.is_dir():
        return
    for partial_dir in sorted(output_root.glob(f"{PARTIAL_DIR_PREFIX}*")):
        if partial_dir.is_dir() and not partial_dir.is_symlink():
            shutil.rmtree(partial_dir)
            print(f"Removed unfinished output: {partial_dir.name}")


def publish_output(partial_dir: Path, output_dir: Path) -> None:
    """Retry transient Windows/OneDrive sharing locks without overwriting data."""
    for attempt in range(6):
        if output_dir.exists():
            raise FileExistsError(f"Refusing to replace existing output: {output_dir}")
        try:
            partial_dir.rename(output_dir)
            return
        except PermissionError:
            if attempt == 5:
                raise
            sleep(0.25 * 2**attempt)


def view_settings(args: argparse.Namespace) -> set[tuple]:
    """Return the per-view settings this run would record in a manifest."""
    output_width, output_height = args.output_size
    return {
        (
            yaw_deg,
            pitch_deg,
            args.horizontal_fov_deg,
            output_width,
            output_height,
            args.jpeg_quality,
        )
        for yaw_deg, pitch_deg in product(args.yaw_angles_deg, args.pitch_angles_deg)
    }


def read_manifest_settings(manifest_path: Path) -> set[tuple] | None:
    """Return the per-view settings in an existing manifest, or None if unreadable."""
    try:
        with manifest_path.open(newline="", encoding="utf-8") as manifest_file:
            return {
                (
                    float(row["yaw_deg"]),
                    float(row["pitch_deg"]),
                    float(row["hfov_deg"]),
                    int(row["width"]),
                    int(row["height"]),
                    int(row["jpeg_quality"]),
                )
                for row in csv.DictReader(manifest_file)
            }
    except (OSError, KeyError, TypeError, ValueError):
        return None


def run_batch(args: argparse.Namespace) -> Path:
    """Save views under each source filename stem, skipping existing results."""
    source_paths = find_images(args.input_path)
    check_source_names(source_paths)

    fingerprints = {}
    pending_paths = []
    for source_path in source_paths:
        source_output_dir = args.output_root / source_path.stem
        if not source_output_dir.exists():
            pending_paths.append(source_path)
            continue
        if not source_output_dir.is_dir():
            raise ValueError(
                f"Expected an output folder, found a file: {source_output_dir}"
            )
        fingerprints[source_path] = source_fingerprint(source_path, args)
        if not output_matches(source_output_dir, fingerprints[source_path]):
            raise ValueError(
                f"{source_output_dir.name}: existing results are incomplete, legacy, "
                "or differ in source/settings; use a new --output directory."
            )

    skipped_count = len(source_paths) - len(pending_paths)
    # Apply --limit after skipping so it always selects new work.
    if args.image_limit is not None:
        pending_paths = pending_paths[: args.image_limit]
    if not pending_paths:
        print(f"No new images to process. Skipped {skipped_count} existing results.")
        return args.output_root

    validate_images(pending_paths)
    remove_partial_outputs(args.output_root)
    for source_path in pending_paths:
        fingerprints[source_path] = source_fingerprint(source_path, args)
    view_angles = list(product(args.yaw_angles_deg, args.pitch_angles_deg))
    pending_count = len(pending_paths)
    views_per_source = len(view_angles)
    output_width, output_height = args.output_size

    # The ray grid depends only on output size and FOV, so build it once.
    render_size = tuple(dimension * args.supersample for dimension in args.output_size)
    camera_rays = build_camera_rays(render_size, args.horizontal_fov_deg)

    # Include source dimensions, and clear between sizes to keep the total bounded.
    coordinate_cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
    cached_source_size = None
    # Each output pixel needs two float32 source coordinates (4 bytes each).
    required_cache_bytes = views_per_source * math.prod(render_size) * 2 * 4
    use_map_cache = pending_count > 1 and required_cache_bytes <= MAX_MAP_CACHE_BYTES

    args.output_root.mkdir(parents=True, exist_ok=True)
    print(
        f"Sources to process: {pending_count} | Skipped: {skipped_count} | "
        f"Views per source: {views_per_source}"
    )
    print(f"Output: {args.output_root}")
    start_time = perf_counter()

    for source_index, source_path in enumerate(pending_paths, start=1):
        panorama_rgb = load_panorama(source_path)
        source_output_dir = args.output_root / source_path.stem
        source_size = (panorama_rgb.shape[1], panorama_rgb.shape[0])
        if source_size != cached_source_size:
            coordinate_cache.clear()
            cached_source_size = source_size

        # Publish the final folder only after every view and its manifest are ready.
        # On an error the partial folder is removed, so the source can be retried.
        with TemporaryDirectory(
            prefix=f"{PARTIAL_DIR_PREFIX}{source_path.stem}-", dir=args.output_root
        ) as partial_dir_name:
            partial_dir = Path(partial_dir_name)
            manifest_path = partial_dir / "manifest.csv"
            with manifest_path.open("w", newline="", encoding="utf-8") as manifest_file:
                manifest_writer = csv.DictWriter(
                    manifest_file, fieldnames=MANIFEST_COLUMNS
                )
                manifest_writer.writeheader()

                for view_index, (yaw_deg, pitch_deg) in enumerate(view_angles):
                    coordinate_key = (*source_size, yaw_deg, pitch_deg)
                    if coordinate_key in coordinate_cache:
                        source_u, source_v = coordinate_cache[coordinate_key]
                    else:
                        rotated_rays = rotate_camera(camera_rays, yaw_deg, pitch_deg)
                        source_u, source_v = directions_to_pixels(
                            rotated_rays, source_size
                        )
                        del rotated_rays
                        if use_map_cache:
                            coordinate_cache[coordinate_key] = (source_u, source_v)

                    view_rgb = sample_bilinear(panorama_rgb, source_u, source_v)
                    # "z" turns -0 into +0 so a zero pitch is always named "+0".
                    view_filename = (
                        f"view_{view_index:02d}_yaw_{yaw_deg:g}"
                        f"_pitch_{pitch_deg:+zg}.jpg"
                    )
                    with Image.fromarray(view_rgb) as view_image:
                        if args.supersample > 1:
                            with view_image.resize(
                                args.output_size, Image.Resampling.LANCZOS
                            ) as reduced:
                                reduced.save(
                                    partial_dir / view_filename,
                                    quality=args.jpeg_quality,
                                )
                        else:
                            view_image.save(
                                partial_dir / view_filename, quality=args.jpeg_quality
                            )
                    manifest_writer.writerow(
                        {
                            "source_image": source_path.name,
                            # Paths are relative to this source's manifest folder.
                            "view_image": view_filename,
                            "yaw_deg": yaw_deg,
                            "pitch_deg": pitch_deg,
                            "hfov_deg": args.horizontal_fov_deg,
                            "width": output_width,
                            "height": output_height,
                            "jpeg_quality": args.jpeg_quality,
                            "source_width": source_size[0],
                            "source_height": source_size[1],
                            "source_sha256": fingerprints[source_path]["source_sha256"],
                            "supersample": args.supersample,
                        }
                    )

            (partial_dir / "source.json").write_text(
                json.dumps(fingerprints[source_path], indent=2) + "\n", encoding="utf-8"
            )
            publish_output(partial_dir, source_output_dir)

        # Free this panorama before decoding the next one.
        del panorama_rgb
        print(
            f"[{source_index}/{pending_count}] {source_path.name}: "
            f"{views_per_source} views -> {source_output_dir}"
        )

    total_view_count = pending_count * views_per_source
    elapsed_seconds = perf_counter() - start_time
    print(
        f"Saved {total_view_count} views in {elapsed_seconds:.1f}s; "
        f"skipped {skipped_count}."
    )
    return args.output_root


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options and reject invalid settings early."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--input",
        dest="input_path",
        type=Path,
        default=INPUT_DIR,
        metavar="PATH",
        help="Image or input folder",
    )
    parser.add_argument(
        "--output",
        dest="output_root",
        type=Path,
        default=OUTPUT_DIR,
        metavar="DIR",
        help="Parent for per-source result folders",
    )
    direction_options = parser.add_mutually_exclusive_group()
    direction_options.add_argument(
        "--views",
        dest="direction_count",
        type=int,
        metavar="COUNT",
        help="Number of evenly spaced directions",
    )
    direction_options.add_argument(
        "--yaws",
        dest="yaw_angles_deg",
        type=float,
        nargs="+",
        metavar="DEG",
        help="Custom yaw angles in degrees",
    )
    parser.add_argument(
        "--pitches",
        dest="pitch_angles_deg",
        type=float,
        nargs="+",
        default=PITCH_ANGLES_DEG,
        metavar="DEG",
        help="Pitch angles in degrees",
    )
    parser.add_argument(
        "--fov",
        dest="horizontal_fov_deg",
        type=float,
        default=HORIZONTAL_FOV_DEG,
        metavar="DEG",
        help="Horizontal FOV in degrees",
    )
    parser.add_argument(
        "--size",
        dest="output_size",
        type=int,
        nargs=2,
        default=OUTPUT_SIZE,
        metavar=("WIDTH", "HEIGHT"),
    )
    parser.add_argument(
        "--quality",
        dest="jpeg_quality",
        type=int,
        default=JPEG_QUALITY,
        metavar="QUALITY",
        help="JPEG quality: 1-100",
    )
    parser.add_argument(
        "--supersample",
        type=int,
        choices=(1, 2, 3, 4),
        default=SUPERSAMPLE,
        help="Projection scale before Lanczos reduction (default: 2; 1 disables)",
    )
    parser.add_argument(
        "--limit",
        dest="image_limit",
        type=int,
        metavar="COUNT",
        help="Process at most COUNT new source images",
    )
    args = parser.parse_args(argv)

    if args.direction_count is not None:
        if args.direction_count <= 0:
            parser.error("--views must be positive.")
        args.yaw_angles_deg = [
            direction_index * 360 / args.direction_count
            for direction_index in range(args.direction_count)
        ]
    elif args.yaw_angles_deg is None:
        args.yaw_angles_deg = list(YAW_ANGLES_DEG)

    # argparse does not apply type conversion to non-string defaults.
    # Normalize defaults and CLI overrides to the same types before validation.
    args.yaw_angles_deg = [float(yaw_deg) for yaw_deg in args.yaw_angles_deg]
    args.pitch_angles_deg = [float(pitch_deg) for pitch_deg in args.pitch_angles_deg]
    args.horizontal_fov_deg = float(args.horizontal_fov_deg)
    args.output_size = tuple(args.output_size)

    if not args.yaw_angles_deg or not all(
        math.isfinite(yaw_deg) for yaw_deg in args.yaw_angles_deg
    ):
        parser.error("Yaw angles must be nonempty and finite.")
    args.yaw_angles_deg = [yaw_deg % 360 for yaw_deg in args.yaw_angles_deg]
    if len(set(args.yaw_angles_deg)) != len(args.yaw_angles_deg):
        parser.error("Yaw angles must be unique after wrapping to [0, 360).")
    # Chained comparisons are False for NaN, so NaN is rejected here as well.
    if not args.pitch_angles_deg or any(
        not -90 <= pitch_deg <= 90 for pitch_deg in args.pitch_angles_deg
    ):
        parser.error("Pitch angles must be nonempty and within [-90, 90].")
    if len(set(args.pitch_angles_deg)) != len(args.pitch_angles_deg):
        parser.error("Pitch angles must be unique.")
    if not 0 < args.horizontal_fov_deg < 180:
        parser.error("Horizontal FOV must be within (0, 180) degrees.")
    if min(args.output_size) <= 0:
        parser.error("Output width and height must be positive.")
    if not 1 <= args.jpeg_quality <= 100:
        parser.error("JPEG quality must be within [1, 100].")
    if args.image_limit is not None and args.image_limit <= 0:
        parser.error("--limit must be positive.")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        run_batch(args)
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
