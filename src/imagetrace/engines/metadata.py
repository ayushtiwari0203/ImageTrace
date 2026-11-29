"""Reliable EXIF and technical metadata inspection without guessing missing fields."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional

import piexif
from PIL import ExifTags, Image
from pydantic import BaseModel, Field

from imagetrace.data.validation import compute_file_sha256, detect_image_signature

METADATA_DISCLAIMER = (
    "Metadata inspection reports only fields actually present in the file container. "
    "Missing, stripped, or unavailable EXIF, camera, timestamp, or GPS values cannot be reconstructed."
)


def _decode_value(val: Any) -> Any:
    if isinstance(val, bytes):
        try:
            text = val.decode("utf-8", errors="replace").strip("\x00 ").strip()
            return text if text else f"<binary {len(val)} bytes>"
        except Exception:
            return f"<binary {len(val)} bytes>"
    if isinstance(val, tuple):
        if len(val) == 2 and all(isinstance(x, int) for x in val) and val[1] != 0:
            return round(val[0] / val[1], 6)
        return [_decode_value(v) for v in val]
    if isinstance(val, list):
        return [_decode_value(v) for v in val]
    if isinstance(val, (int, float, str, bool)) or val is None:
        return val
    return str(val)


def _dms_to_decimal(dms: Any, ref: Any) -> Optional[float]:
    try:
        vals = [num / den for num, den in dms if den != 0]
        if len(vals) != 3:
            return None
        deg = vals[0] + vals[1] / 60.0 + vals[2] / 3600.0
        ref_str = ref.decode("utf-8", errors="ignore").strip().upper() if isinstance(ref, bytes) else str(ref).upper()
        if ref_str in {"S", "W"}:
            deg = -deg
        return round(deg, 6)
    except Exception:
        return None


class MetadataReport(BaseModel):
    """Structured technical and EXIF metadata inspection report."""

    status: str = "completed"
    file_size_bytes: int
    sha256: str
    detected_format: Optional[str]
    width: int
    height: int
    color_mode: str
    has_icc_profile: bool
    has_exif: bool
    orientation: Optional[int] = None
    camera_make: Optional[str] = None
    camera_model: Optional[str] = None
    lens_model: Optional[str] = None
    software: Optional[str] = None
    datetime_original: Optional[str] = None
    datetime_digitized: Optional[str] = None
    exposure_time: Optional[Any] = None
    f_number: Optional[Any] = None
    iso_speed: Optional[Any] = None
    focal_length: Optional[Any] = None
    gps_present: bool = False
    gps_latitude: Optional[float] = None
    gps_longitude: Optional[float] = None
    gps_altitude_m: Optional[float] = None
    unavailable_fields: list[str] = Field(default_factory=list)
    raw_exif_fields: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    duration_ms: float = 0.0
    disclaimer: str = METADATA_DISCLAIMER


def inspect_image_metadata(image_path: Path, include_gps: bool = True) -> MetadataReport:
    """Inspect technical properties and EXIF metadata safely without mutating the source file."""
    start = time.perf_counter()
    target = Path(image_path)
    warnings: list[str] = [METADATA_DISCLAIMER]

    file_size = target.stat().st_size
    sha256 = compute_file_sha256(target)
    with target.open("rb") as handle:
        header = handle.read(32)
    detected_format = detect_image_signature(header)

    with Image.open(target) as im:
        width, height = im.size
        color_mode = im.mode
        has_icc = "icc_profile" in im.info and bool(im.info.get("icc_profile"))
        exif_bytes = im.info.get("exif")
        pil_exif = im.getexif()

    parsed_fields: dict[str, Any] = {}
    has_exif = bool(exif_bytes) or len(pil_exif) > 0

    for tag_id, value in pil_exif.items():
        tag_name = ExifTags.TAGS.get(tag_id, f"Tag_{tag_id}")
        if tag_name == "MakerNote" and isinstance(value, bytes):
            parsed_fields[tag_name] = f"<MakerNote {len(value)} bytes>"
        else:
            parsed_fields[tag_name] = _decode_value(value)

    # Parse detailed Exif/GPS IFDs via piexif when EXIF bytes are present
    gps_present = False
    gps_lat: Optional[float] = None
    gps_lon: Optional[float] = None
    gps_alt: Optional[float] = None

    if exif_bytes:
        try:
            exif_dict = piexif.load(exif_bytes)
            for ifd_name in ("0th", "Exif"):
                for tag_id, val in exif_dict.get(ifd_name, {}).items():
                    tag_info = piexif.TAGS.get(ifd_name, {}).get(tag_id, {})
                    name = tag_info.get("name", ExifTags.TAGS.get(tag_id, f"{ifd_name}_{tag_id}"))
                    if name == "MakerNote" and isinstance(val, bytes):
                        parsed_fields[name] = f"<MakerNote {len(val)} bytes>"
                    else:
                        parsed_fields[name] = _decode_value(val)

            gps_ifd = exif_dict.get("GPS", {})
            if gps_ifd:
                gps_present = True
                if include_gps:
                    lat_dms = gps_ifd.get(piexif.GPSIFD.GPSLatitude)
                    lat_ref = gps_ifd.get(piexif.GPSIFD.GPSLatitudeRef, b"N")
                    lon_dms = gps_ifd.get(piexif.GPSIFD.GPSLongitude)
                    lon_ref = gps_ifd.get(piexif.GPSIFD.GPSLongitudeRef, b"E")
                    alt_val = gps_ifd.get(piexif.GPSIFD.GPSAltitude)
                    if lat_dms:
                        gps_lat = _dms_to_decimal(lat_dms, lat_ref)
                    if lon_dms:
                        gps_lon = _dms_to_decimal(lon_dms, lon_ref)
                    if isinstance(alt_val, tuple) and len(alt_val) == 2 and alt_val[1] != 0:
                        gps_alt = round(alt_val[0] / alt_val[1], 2)
                else:
                    warnings.append("GPS coordinates were redacted for privacy in this export.")
        except Exception as exc:
            warnings.append(f"Malformed EXIF IFD encountered; partial tags only ({exc}).")

    def _str_or_none(key: str) -> Optional[str]:
        val = parsed_fields.get(key)
        if val is None or val == "":
            return None
        return str(val)

    orientation = parsed_fields.get("Orientation")
    orientation_int = int(orientation) if isinstance(orientation, int) else None

    camera_make = _str_or_none("Make")
    camera_model = _str_or_none("Model")
    lens_model = _str_or_none("LensModel")
    software = _str_or_none("Software")
    dt_orig = _str_or_none("DateTimeOriginal")
    dt_dig = _str_or_none("DateTimeDigitized")
    exposure = parsed_fields.get("ExposureTime")
    f_num = parsed_fields.get("FNumber")
    iso = parsed_fields.get("ISOSpeedRatings") or parsed_fields.get("PhotographicSensitivity")
    focal = parsed_fields.get("FocalLength")

    unavailable: list[str] = []
    tracked = {
        "orientation": orientation_int,
        "camera_make": camera_make,
        "camera_model": camera_model,
        "lens_model": lens_model,
        "software": software,
        "datetime_original": dt_orig,
        "datetime_digitized": dt_dig,
        "exposure_time": exposure,
        "f_number": f_num,
        "iso_speed": iso,
        "focal_length": focal,
        "gps_coordinates": gps_lat if gps_present else None,
    }
    for k, v in tracked.items():
        if v is None:
            unavailable.append(k)

    if not has_exif:
        warnings.append("No EXIF metadata container found in this file (likely stripped or PNG/WebP without EXIF).")

    return MetadataReport(
        status="completed",
        file_size_bytes=file_size,
        sha256=sha256,
        detected_format=detected_format,
        width=width,
        height=height,
        color_mode=color_mode,
        has_icc_profile=has_icc,
        has_exif=has_exif,
        orientation=orientation_int,
        camera_make=camera_make,
        camera_model=camera_model,
        lens_model=lens_model,
        software=software,
        datetime_original=dt_orig,
        datetime_digitized=dt_dig,
        exposure_time=exposure,
        f_number=f_num,
        iso_speed=iso,
        focal_length=focal,
        gps_present=gps_present,
        gps_latitude=gps_lat,
        gps_longitude=gps_lon,
        gps_altitude_m=gps_alt,
        unavailable_fields=unavailable,
        raw_exif_fields=parsed_fields,
        warnings=warnings,
        duration_ms=(time.perf_counter() - start) * 1000.0,
    )
