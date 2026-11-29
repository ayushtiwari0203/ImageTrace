"""Tests for EXIF and technical metadata inspection covering present and stripped EXIF."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import piexif
from PIL import Image

from imagetrace.engines.metadata import inspect_image_metadata


def test_metadata_with_present_exif_and_gps(tmp_path: Path) -> None:
    img_path = tmp_path / "with_exif.jpg"
    arr = np.full((64, 80, 3), 120, dtype=np.uint8)
    exif_dict = {
        "0th": {
            piexif.ImageIFD.Make: b"Canon",
            piexif.ImageIFD.Model: b"EOS R6",
            piexif.ImageIFD.Software: b"Firmware 1.5",
            piexif.ImageIFD.Orientation: 1,
        },
        "Exif": {
            piexif.ExifIFD.DateTimeOriginal: b"2025:06:15 10:30:00",
            piexif.ExifIFD.ISOSpeedRatings: 400,
        },
        "GPS": {
            piexif.GPSIFD.GPSLatitudeRef: b"N",
            piexif.GPSIFD.GPSLatitude: ((28, 1), (36, 1), (50, 1)),
            piexif.GPSIFD.GPSLongitudeRef: b"E",
            piexif.GPSIFD.GPSLongitude: ((77, 1), (12, 1), (32, 1)),
        },
    }
    Image.fromarray(arr, mode="RGB").save(img_path, format="JPEG", exif=piexif.dump(exif_dict))

    report = inspect_image_metadata(img_path, include_gps=True)
    assert report.has_exif is True
    assert report.camera_make == "Canon"
    assert report.camera_model == "EOS R6"
    assert report.datetime_original == "2025:06:15 10:30:00"
    assert report.gps_present is True
    assert report.gps_latitude is not None and abs(report.gps_latitude - 28.613889) < 1e-4
    assert report.gps_longitude is not None and abs(report.gps_longitude - 77.208889) < 1e-4

    redacted = inspect_image_metadata(img_path, include_gps=False)
    assert redacted.gps_present is True
    assert redacted.gps_latitude is None
    assert redacted.gps_longitude is None


def test_metadata_with_stripped_exif_reports_unavailable(tmp_path: Path) -> None:
    img_path = tmp_path / "stripped.png"
    arr = np.full((64, 64, 3), 90, dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(img_path, format="PNG")

    report = inspect_image_metadata(img_path)
    assert report.has_exif is False
    assert report.camera_make is None
    assert report.camera_model is None
    assert report.datetime_original is None
    assert report.gps_present is False
    assert "camera_make" in report.unavailable_fields
    assert "gps_coordinates" in report.unavailable_fields
