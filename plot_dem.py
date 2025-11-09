#!/usr/bin/env python3
"""
Simplified DEM visualizer:
  * Keep only terrain above (altitude - 25 m).
  * Render a hex grid marking obstacle cells.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import rasterio

ALTITUDE_BUFFER_M = 25.0
DEFAULT_HEX_STEP = 10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Show only the terrain above (altitude - 25 m) using a hex grid."
    )
    parser.add_argument(
        "-i",
        "--input",
        default="resource/n38_e127_1arc_v3.tif",
        help="Path to the GeoTIFF DEM (default: %(default)s).",
    )
    parser.add_argument(
        "-a",
        "--altitude",
        required=True,
        type=float,
        help="Vehicle altitude in meters. Anything above (altitude - 25 m) is treated as obstacle.",
    )
    parser.add_argument(
        "--hex-step",
        type=int,
        default=DEFAULT_HEX_STEP,
        help="Number of raster pixels per hex cell (default: %(default)s).",
    )
    parser.add_argument(
        "--color",
        default="#bfbfbf",
        help="Fill color for obstacle hexes (default: %(default)s).",
    )
    parser.add_argument(
        "--edge-color",
        default="#c7c7c7",
        help="Edge color for hexes (default: %(default)s).",
    )
    parser.add_argument(
        "--edge-width",
        type=float,
        default=0.15,
        help="Hex edge width in points (default: %(default)s).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.8,
        help="Hex fill alpha (default: %(default)s).",
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Optional file path to save the figure instead of opening a window.",
    )
    parser.add_argument(
        "--backend",
        help="Matplotlib backend to use (default: auto-detect interactive backend).",
    )
    parser.add_argument(
        "--query",
        action="append",
        nargs=2,
        metavar=("LON", "LAT"),
        type=float,
        help="Longitude/latitude pairs to locate within the hex grid (repeatable).",
    )
    return parser.parse_args()


def load_pyplot(
    requested_backend: str | None, force_headless: bool
) -> Tuple["matplotlib.pyplot", bool]:
    """Return pyplot and whether we had to fall back to a headless backend."""
    import matplotlib

    def init_backend(name: str):
        matplotlib.use(name, force=True)
        import matplotlib.pyplot as plt  # type: ignore

        return plt

    if force_headless:
        plt = init_backend("Agg")
        return plt, True

    if requested_backend:
        try:
            plt = init_backend(requested_backend)
            backend_name = plt.get_backend().lower()
            return plt, backend_name == "agg"
        except Exception as exc:  # pragma: no cover - defensive
            raise RuntimeError(
                f"Failed to initialize backend '{requested_backend}': {exc}"
            ) from exc

    for candidate in ("TkAgg", "QtAgg", "Qt5Agg", "Qt4Agg", "WXAgg"):
        try:
            plt = init_backend(candidate)
            return plt, False
        except Exception:
            sys.modules.pop("matplotlib.pyplot", None)

    plt = init_backend("Agg")
    return plt, True


def compute_obstacle_mask(
    dem: np.ma.MaskedArray | np.ndarray, threshold: float
) -> np.ndarray:
    """Return boolean mask of obstacle pixels (>= threshold)."""
    if np.ma.isMaskedArray(dem):
        valid = ~np.ma.getmaskarray(dem)
        data = dem.data
    else:
        valid = np.ones_like(dem, dtype=bool)
        data = dem
    return (data >= threshold) & valid


def aggregate_to_hex(mask: np.ndarray, step: int) -> np.ndarray:
    """Group pixels into step x step blocks and flag occupied ones."""
    step = max(step, 1)
    height, width = mask.shape
    nrows = max(1, (height + step - 1) // step)
    ncols = max(1, (width + step - 1) // step)

    occupancy = np.zeros((nrows, ncols), dtype=bool)
    for row in range(nrows):
        row_slice = slice(row * step, min((row + 1) * step, height))
        for col in range(ncols):
            col_slice = slice(col * step, min((col + 1) * step, width))
            occupancy[row, col] = np.any(mask[row_slice, col_slice])
    return occupancy


def generate_hex_geometry(
    bounds: rasterio.coords.BoundingBox, shape: Tuple[int, int]
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Return polygon vertices, center coordinates, and transform info."""
    nrows, ncols = shape
    sqrt3 = math.sqrt(3.0)
    template = np.array(
        [
            (0.0, 1.0),
            (sqrt3 / 2.0, 0.5),
            (sqrt3 / 2.0, -0.5),
            (0.0, -1.0),
            (-sqrt3 / 2.0, -0.5),
            (-sqrt3 / 2.0, 0.5),
        ],
        dtype=float,
    )

    polygons_norm = np.empty((nrows * ncols, 6, 2), dtype=float)
    centers_norm = np.empty((nrows * ncols, 2), dtype=float)

    idx = 0
    for row in range(nrows):
        center_y = 1.5 * row
        for col in range(ncols):
            center_x = sqrt3 * (col + 0.5 * (row & 1))
            centers_norm[idx] = (center_x, center_y)
            polygons_norm[idx] = template + np.array([center_x, center_y])
            idx += 1

    x_min = polygons_norm[:, :, 0].min()
    x_max = polygons_norm[:, :, 0].max()
    y_min = polygons_norm[:, :, 1].min()
    y_max = polygons_norm[:, :, 1].max()

    lon_span = bounds.right - bounds.left
    lat_span = bounds.top - bounds.bottom
    scale_x = lon_span / (x_max - x_min if x_max != x_min else 1.0)
    scale_y = lat_span / (y_max - y_min if y_max != y_min else 1.0)

    polygons = np.empty_like(polygons_norm)
    polygons[:, :, 0] = bounds.left + (polygons_norm[:, :, 0] - x_min) * scale_x
    polygons[:, :, 1] = bounds.top - (polygons_norm[:, :, 1] - y_min) * scale_y

    centers = np.empty_like(centers_norm)
    centers[:, 0] = bounds.left + (centers_norm[:, 0] - x_min) * scale_x
    centers[:, 1] = bounds.top - (centers_norm[:, 1] - y_min) * scale_y

    transform = {
        "x_min": x_min,
        "y_min": y_min,
        "scale_x": scale_x,
        "scale_y": scale_y,
        "sqrt3": sqrt3,
        "nrows": nrows,
        "ncols": ncols,
    }
    return polygons, centers.reshape((nrows, ncols, 2)), transform


def build_hex_collection(
    polygons: np.ndarray,
    occupancy: np.ndarray,
    face_color: str,
    edge_color: str,
    edge_width: float,
    alpha: float,
    empty_face_color: str = "none",
):
    """Create a PolyCollection for the occupied hex cells."""
    from matplotlib import colors as mcolors
    from matplotlib.collections import PolyCollection

    fill_rgba = mcolors.to_rgba(face_color, alpha=alpha)
    empty_rgba = (
        mcolors.to_rgba(empty_face_color, alpha=alpha)
        if empty_face_color != "none"
        else (0.0, 0.0, 0.0, 0.0)
    )

    occ_flat = occupancy.reshape(-1)
    facecolors = np.where(
        occ_flat[:, None],
        np.array(fill_rgba)[None, :],
        np.array(empty_rgba)[None, :],
    )

    collection = PolyCollection(
        polygons,
        facecolors=facecolors,
        edgecolors=edge_color,
        linewidths=edge_width,
        alpha=alpha,
    )
    collection.set_zorder(2)
    collection.set_rasterized(True)
    return collection


def cube_round(q: float, r: float, s: float) -> Tuple[int, int, int]:
    rq = round(q)
    rr = round(r)
    rs = round(s)

    dq = abs(rq - q)
    dr = abs(rr - r)
    ds = abs(rs - s)

    if dq > dr and dq > ds:
        rq = -rr - rs
    elif dr > ds:
        rr = -rq - rs
    else:
        rs = -rq - rr
    return rq, rr, rs


def lonlat_to_hex(
    lon: float, lat: float, bounds: rasterio.coords.BoundingBox, transform: dict
) -> Tuple[int, int] | None:
    """Convert lon/lat to (row, col) indices in the hex grid."""
    x = (lon - bounds.left) / transform["scale_x"] + transform["x_min"]
    y = (bounds.top - lat) / transform["scale_y"] + transform["y_min"]

    sqrt3 = transform["sqrt3"]
    q = (sqrt3 / 3.0) * x - (1.0 / 3.0) * y
    r = (2.0 / 3.0) * y
    s = -q - r
    rq, rr, _ = cube_round(q, r, s)

    col = rq + ((rr - (rr & 1)) // 2)
    row = rr
    if 0 <= row < transform["nrows"] and 0 <= col < transform["ncols"]:
        return row, col
    return None


def main() -> None:
    args = parse_args()
    plt, headless_backend = load_pyplot(
        requested_backend=args.backend, force_headless=bool(args.output)
    )

    tif_path = Path(args.input)
    if not tif_path.exists():
        raise FileNotFoundError(f"GeoTIFF not found: {tif_path}")

    with rasterio.open(tif_path) as dataset:
        dem = dataset.read(1, masked=True)
        bounds = dataset.bounds

    threshold = args.altitude - ALTITUDE_BUFFER_M
    mask = compute_obstacle_mask(dem, threshold)
    occupancy = aggregate_to_hex(mask, args.hex_step)
    polygons, centers, transform = generate_hex_geometry(
        bounds, occupancy.shape
    )

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_facecolor("#ffffff")
    ax.set_xlim(bounds.left, bounds.right)
    ax.set_ylim(bounds.bottom, bounds.top)
    ax.set_xlabel("Longitude (deg)")
    ax.set_ylabel("Latitude (deg)")
    ax.set_title(
        f"Obstacle grid >= {threshold:.1f} m (altitude {args.altitude:.1f} m)"
    )

    collection = build_hex_collection(
        polygons=polygons,
        occupancy=occupancy,
        face_color=args.color,
        edge_color=args.edge_color,
        edge_width=args.edge_width,
        alpha=args.alpha,
        empty_face_color="#ffffff",
    )
    ax.add_collection(collection)
    ax.set_aspect("equal", adjustable="box")
    plt.tight_layout()

    if args.query:
        for lon, lat in args.query:
            hex_idx = lonlat_to_hex(lon, lat, bounds, transform)
            if hex_idx is None:
                print(f"{lon:.6f}, {lat:.6f} -> outside DEM bounds")
                continue
            row, col = hex_idx
            center_lon, center_lat = centers[row, col]
            status = "obstacle" if occupancy[row, col] else "clear"
            print(
                f"{lon:.6f}, {lat:.6f} -> hex(row={row}, col={col}) "
                f"center=({center_lon:.6f}, {center_lat:.6f}) status={status}"
            )

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300)
        print(f"Saved hex grid to {output_path}")
    elif headless_backend:
        fallback = Path("hex_grid.png")
        fig.savefig(fallback, dpi=300)
        print(
            "Interactive backend unavailable; saved figure to "
            f"{fallback.resolve()}"
        )
    else:
        plt.show()


if __name__ == "__main__":
    main()
