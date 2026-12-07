"""Check that a training manifest resolves to readable, correctly typed photos."""

import argparse
import math
from pathlib import Path

from PIL import Image

from scripts.preprocess import PANORAMA_SIZES, load_samples
from tools.extract_phone_gps import read_gps


def haversine_m(a: tuple[float, float], b: tuple[float, float]) -> float:
    lat1, lon1 = map(math.radians, a)
    lat2, lon2 = map(math.radians, b)
    dlat, dlon = lat2 - lat1, lon2 - lon1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * 6_371_000 * math.asin(math.sqrt(h))


def check_manifest(manifest: Path, compare_exif_gps: bool = False, tolerance_m: float = 15):
    samples = load_samples(manifest)
    errors = []
    exif_checked = exif_missing = 0

    for row_number, sample in enumerate(samples, start=2):
        try:
            with Image.open(sample.image_path) as image:
                size = image.size
                orientation = image.getexif().get(274, 1)
                image.verify()
        except Exception as error:
            errors.append(f"CSV row {row_number}: cannot read {sample.image_path}: {error}")
            continue

        if sample.image_type == "panorama":
            if size not in PANORAMA_SIZES:
                errors.append(
                    f"CSV row {row_number}: panorama has unsupported dimensions {size}: "
                    f"{sample.image_path}"
                )
            if orientation != 1:
                errors.append(
                    f"CSV row {row_number}: panorama must be upright (EXIF orientation 1): "
                    f"{sample.image_path}"
                )

        if compare_exif_gps and sample.image_type == "photo":
            try:
                coordinates = read_gps(sample.image_path)
            except (OSError, ValueError, KeyError, TypeError) as error:
                errors.append(
                    f"CSV row {row_number}: cannot read EXIF GPS from "
                    f"{sample.image_path}: {error}"
                )
                continue
            if coordinates is None:
                exif_missing += 1
                continue
            exif_checked += 1
            distance = haversine_m(
                (sample.latitude, sample.longitude), coordinates[:2]
            )
            if distance > tolerance_m:
                errors.append(
                    f"CSV row {row_number}: CSV GPS differs from photo EXIF by "
                    f"{distance:.1f} m: {sample.image_path}"
                )

    print(f"Manifest: {manifest.resolve()}")
    print(f"Sources: {len(samples)} ({sum(s.image_type == 'panorama' for s in samples)} panoramas, "
          f"{sum(s.image_type == 'photo' for s in samples)} photos)")
    if compare_exif_gps:
        print(f"Photo EXIF GPS compared: {exif_checked}; missing GPS: {exif_missing}")
    if errors:
        print(f"Problems: {len(errors)}")
        for error in errors:
            print(f"- {error}")
        return 1
    print("All manifest paths resolve to readable images; type checks passed.")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", nargs="?", type=Path, default=Path("data/train.csv"))
    parser.add_argument(
        "--compare-exif-gps",
        action="store_true",
        help="Compare phone-photo CSV coordinates with embedded EXIF GPS when present.",
    )
    parser.add_argument("--tolerance-m", type=float, default=15.0)
    args = parser.parse_args()
    if not math.isfinite(args.tolerance_m) or args.tolerance_m < 0:
        parser.error("--tolerance-m must be finite and nonnegative")
    try:
        return check_manifest(args.manifest, args.compare_exif_gps, args.tolerance_m)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Manifest check failed: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
