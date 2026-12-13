"""The contract every raster format shares, checked through each of them."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from walsh.image import PPMImage


@pytest.mark.parametrize(
    "cls_name", ["BMPImage", "PNGImage", "PPMImage", "PAMImage", "TIFFImage", "NPYImage"]
)
@pytest.mark.parametrize(("width", "height", "count"), [(4, 4, 3), (2, 2, 16), (2, 2, 0)])
def test_save_rejects_a_pixel_count_that_contradicts_the_dimensions(
    tmp_path: Path, cls_name: str, width: int, height: int, count: int
) -> None:
    """The contract RasterImage documents but never used to enforce.

    Too few pixels wrote a file no reader in this package can load; too many
    dropped the surplus with no error at all, and left the BMP size fields
    contradicting the body. The check runs before any header is written, so a
    rejected save leaves nothing behind.
    """
    import walsh.image as image_package

    cls = getattr(image_package, cls_name)
    image = cls()
    image.set_dimensions(width, height)
    image.set_raw_data([(index % 256, 0, 0) for index in range(count)])

    path = tmp_path / "wrong.out"
    with pytest.raises(ValueError, match="require"):
        image.save(str(path))
    assert not path.exists(), "a rejected save must not leave a file behind"


@pytest.mark.parametrize(
    "cls_name", ["BMPImage", "PNGImage", "PPMImage", "PAMImage", "TIFFImage", "NPYImage"]
)
def test_save_accepts_an_exactly_matching_pixel_count(tmp_path: Path, cls_name: str) -> None:
    """The guard must not reject the ordinary case."""
    import walsh.image as image_package
    from conftest import gradient_pixels

    cls = getattr(image_package, cls_name)
    image = cls()
    image.set_dimensions(4, 3)
    image.set_raw_data(gradient_pixels(4, 3))

    path = tmp_path / "right.out"
    image.save(str(path))
    assert path.stat().st_size > 0


@pytest.mark.parametrize(
    "pixels",
    [
        [(10, 20, 30, 255), (40, 50, 60, 255)],
        [(1, 2), (3, 4, 5, 6)],
        [(1, 2, 3), (4, 5)],
    ],
)
def test_set_raw_data_checks_each_pixel_before_flattening(pixels: list[tuple[int, ...]]) -> None:
    """A short pixel and a long one can still add up to the right sample count."""
    image = PPMImage()
    image.set_raw_data([(7, 8, 9)])
    with pytest.raises(ValueError, match="3 channels"):
        image.set_raw_data(pixels)
    assert image.get_raw_data() == [(7, 8, 9)]


@pytest.mark.parametrize(
    "channel",
    [
        1.9,
        np.float32(2),
        True,
        "3",
        -1,
        256,
        np.int64(1000),
        np.uint64(2**64 - 1),
        np.timedelta64(5, "s"),
    ],
)
def test_set_raw_data_refuses_lossy_channel_casts(channel: object) -> None:
    """Converting straight to uint8 can truncate a float or wrap a NumPy integer."""
    with pytest.raises(ValueError, match="integers in 0-255"):
        PPMImage().set_raw_data([(1, 2, 3), (4, 5, channel)])


def test_set_raw_data_accepts_python_and_numpy_integer_channels() -> None:
    """The endpoints are valid with either signed or unsigned integer samples."""
    image = PPMImage()
    image.set_raw_data([(0, np.int64(128), np.uint8(255)), (np.uint64(0), 1, 255)])
    assert image.get_raw_data() == [(0, 128, 255), (0, 1, 255)]
