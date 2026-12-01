"""Extract EXIF GPS coordinates from phone photos, including HEIC originals.

Run this file in VS Code with the defaults below, or from the repository:
    python tools/extract_phone_gps.py
    python tools/extract_phone_gps.py --input data/collection/kaede/phone-raw/Evening/A06
    python tools/extract_phone_gps.py --output data/collection/kaede/phone-gps.csv

Folders are scanned recursively. Each photo produces one CSV row.
Names such as A06-E-A.HEIC give point_id=A06, sample_id=A06-E, and phone_view=A.
Date-qualified names A06-20261115-M-A.JPG retain point_id=A06 and include the
date in sample_id, preventing different collection days from sharing an ID.
M/N/A/E mean morning/noon/afternoon/evening. Unknown names leave labels blank.
The sample_id matches the corresponding panorama filename stem/output folder.
Different phone measurements are retained separately, without averaging them.
Missing or invalid GPS leaves coordinates blank; zero is a valid coordinate.
Each run replaces the CSV report. Source photos are only read, never modified.
"""

import argparse
import csv
import math
import re
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import ExifTags, Image
from pillow_heif import register_heif_opener

register_heif_opener()

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = PROJECT_ROOT / "data" / "collection" / "kaede" / "phone-raw"
OUTPUT_CSV = PROJECT_ROOT / "data" / "collection" / "kaede" / "phone-gps.csv"
IMAGE_EXTENSIONS = {".heic", ".heif", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
TIME_OF_DAY = {"M": "morning", "N": "noon", "A": "afternoon", "E": "evening"}
PHOTO_NAME_PATTERN = re.compile(
    r"^(?P<point>.+?)(?:-(?P<date>\d{8}))?-(?P<period>[MNAE])-(?P<view>[A-D])$",
    re.IGNORECASE,
)
CSV_FIELDS = [
    "point_id",
    "sample_id",
    "time_of_day",
    "phone_view",
    "source_image",
    "latitude",
    "longitude",
    "gps_datum",
    "status",
    "error",
]


def find_photos(input_path: Path, limit: int | None = None) -> list[Path]:
    """Find supported photos in deterministic order, including nested folders."""
    if input_path.is_file():
        candidates = [input_path]
    elif input_path.is_dir():
        candidates = sorted(input_path.rglob("*"))
    else:
        raise ValueError(f"Input does not exist: {input_path}")
    sources = [
        path
        for path in candidates
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if limit is not None:
        sources = sources[:limit]
    if not sources:
        raise ValueError(f"No supported photos found: {input_path}")
    return sources


def exif_text(value: str | bytes) -> str:
    """Normalize EXIF ASCII strings, which may include a trailing null byte."""
    if isinstance(value, bytes):
        value = value.decode("ascii")
    return str(value).strip().rstrip("\x00").strip()


def dms_to_decimal(
    components: Sequence[float], reference: str | bytes, *, is_latitude: bool
) -> float:
    """Convert degrees/minutes/seconds and N/S/E/W into signed decimal degrees."""
    if len(components) != 3:
        raise ValueError("A GPS coordinate must contain degrees, minutes, and seconds.")
    degrees, minutes, seconds = (float(value) for value in components)
    if any(
        not math.isfinite(value) or value < 0 for value in (degrees, minutes, seconds)
    ):
        raise ValueError("GPS components must be finite and nonnegative.")
    if not 0 <= minutes < 60 or not 0 <= seconds < 60:
        raise ValueError("GPS minutes and seconds must be within [0, 60).")

    hemisphere = exif_text(reference).upper()
    valid_hemispheres = {"N", "S"} if is_latitude else {"E", "W"}
    if hemisphere not in valid_hemispheres:
        raise ValueError(f"Invalid GPS hemisphere: {hemisphere!r}")

    decimal_degrees = degrees + minutes / 60 + seconds / 3600
    maximum = 90 if is_latitude else 180
    if decimal_degrees > maximum:
        raise ValueError(f"GPS coordinate exceeds {maximum} degrees.")
    if hemisphere in {"S", "W"}:
        decimal_degrees = -decimal_degrees
    return 0.0 if decimal_degrees == 0 else decimal_degrees


def read_gps(source: Path) -> tuple[float, float, str] | None:
    """Read GPS metadata without decoding or rewriting the image pixels."""
    with Image.open(source) as image:
        gps = image.getexif().get_ifd(ExifTags.IFD.GPSInfo)
    if not gps:
        return None

    required_tags = (
        ExifTags.GPS.GPSLatitude,
        ExifTags.GPS.GPSLatitudeRef,
        ExifTags.GPS.GPSLongitude,
        ExifTags.GPS.GPSLongitudeRef,
    )
    if any(tag not in gps for tag in required_tags):
        raise ValueError("EXIF GPS latitude/longitude fields are incomplete.")

    latitude = dms_to_decimal(
        gps[ExifTags.GPS.GPSLatitude],
        gps[ExifTags.GPS.GPSLatitudeRef],
        is_latitude=True,
    )
    longitude = dms_to_decimal(
        gps[ExifTags.GPS.GPSLongitude],
        gps[ExifTags.GPS.GPSLongitudeRef],
        is_latitude=False,
    )
    # Preserve the recorded datum; do not assume one if the tag is absent.
    datum = exif_text(gps.get(ExifTags.GPS.GPSMapDatum, ""))
    return latitude, longitude, datum


def photo_labels(source: Path) -> tuple[str, str, str, str]:
    """Return point, sample, time-of-day, and view labels from the filename."""
    match = PHOTO_NAME_PATTERN.fullmatch(source.stem)
    if match is None:
        return "", "", "", ""
    point_id = match["point"]
    period = match["period"].upper()
    date_suffix = f"-{match['date']}" if match["date"] else ""
    sample_id = f"{point_id}{date_suffix}-{period}"
    return point_id, sample_id, TIME_OF_DAY[period], match["view"].upper()


def extract_row(source: Path, input_root: Path) -> dict[str, str]:
    """Keep a row for every photo, including ones with missing or invalid GPS."""
    point_id, sample_id, time_of_day, phone_view = photo_labels(source)
    row = {
        "point_id": point_id,
        "sample_id": sample_id,
        "time_of_day": time_of_day,
        "phone_view": phone_view,
        "source_image": source.relative_to(input_root).as_posix(),
        "latitude": "",
        "longitude": "",
        "gps_datum": "",
        "status": "missing_gps",
        "error": "",
    }
    try:
        coordinates = read_gps(source)
        if coordinates is None:
            row["error"] = "No EXIF GPSInfo coordinates found."
        else:
            latitude, longitude, datum = coordinates
            row.update(
                latitude=str(latitude),
                longitude=str(longitude),
                gps_datum=datum,
                status="ok",
            )
    except OSError as error:
        row.update(status="read_error", error=str(error))
    except (TypeError, ValueError, ZeroDivisionError, OverflowError) as error:
        row.update(status="invalid_gps", error=str(error))
    return row


def write_report(rows: list[dict[str, str]], output_path: Path) -> None:
    """Replace the report only after the complete CSV has been written."""
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".phone_gps_", dir=output_path.parent) as temporary:
        temporary_path = Path(temporary) / "report.csv"
        # UTF-8 with a BOM also opens correctly in Windows Excel.
        with temporary_path.open("w", encoding="utf-8-sig", newline="") as report:
            writer = csv.DictWriter(report, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        if not temporary_path.resolve().is_relative_to(output_path.parent):
            raise ValueError("Temporary report must stay in the output directory.")
        temporary_path.replace(output_path)


def run_extraction(args: argparse.Namespace) -> Path:
    """Extract one record per photo and save the GPS report."""
    input_path = args.input.resolve()
    input_root = input_path.parent if input_path.is_file() else input_path
    sources = find_photos(input_path, args.limit)
    rows = [extract_row(source, input_root) for source in sources]
    write_report(rows, args.output)

    counts = Counter(row["status"] for row in rows)
    print(f"Photos: {len(rows)} | GPS extracted: {counts['ok']}")
    print(
        f"Missing GPS: {counts['missing_gps']} | "
        f"Invalid GPS: {counts['invalid_gps']} | Read errors: {counts['read_error']}"
    )
    print(f"CSV: {args.output.resolve()}")
    if counts["ok"] == 0:
        print(
            "No GPS coordinates were extracted. Use original photos that retain "
            "location metadata; missing coordinates are blank in the CSV.",
            file=sys.stderr,
        )
    return args.output


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read CLI overrides; VS Code's Run button uses the defaults above."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=INPUT_DIR,
        help="Photo or folder; scans subfolders",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_CSV,
        help="CSV report to create or replace",
    )
    parser.add_argument("--limit", type=int, help="Process only the first N photos")
    args = parser.parse_args(argv)
    if args.output.suffix.lower() != ".csv":
        parser.error("--output must be a .csv file.")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive.")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        run_extraction(args)
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
