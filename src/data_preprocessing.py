"""
data_preprocessing.py
=====================
Sentinel2ToPrithviConverter — extract 6-band GeoTIFF + OMNI_SCL cloud mask
from a Sentinel-2 L2A SAFE directory for use with Prithvi-EO-2.0-300M-BurnScars.

Band order (fixed, matches Prithvi config):
  [0] B02  Blue       (10m native)
  [1] B03  Green      (10m native)
  [2] B04  Red        (10m native)
  [3] B8A  Narrow-NIR (20m → bilinear 10m)  ** NOT B08 **
  [4] B11  SWIR1      (20m → bilinear 10m)
  [5] B12  SWIR2      (20m → bilinear 10m)

Baseline correction (acquisitions after 2022-01-25):
  reflectance = (DN - 1000) / 10000.0
  DN=0 and reflectance=-0.1 → NaN (instrument nodata)

Cloud mask (OMNI_SCL):
  0 = Clear (keep)
  1 = Thick Cloud  → masked (invalid)
  2 = Thin Cloud   → masked (invalid)
  3 = Cloud Shadow → masked (invalid)
  Fallback to SCL if OMNI_SCL absent: filter {1, 2, 3, 8, 9}
"""

from __future__ import annotations

import glob
import logging
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import List, Optional, Tuple, Iterator

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.warp import reproject as rio_reproject

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────

# Sentinel-2 SAFE archive roots — support both Docker container paths and host paths
# Docker: /fs2 and /fs7 are mounted at /workspaces/fs2 and /workspaces/fs7
SENTINEL2_ROOTS_NEW = [
    "/workspaces/fs2/sentinel2/tiles",  # Docker container (2025+)
    "/fs2/sentinel2/tiles",             # host direct
]
SENTINEL2_ROOTS_OLD = [
    "/workspaces/fs7/sentinel2/tiles",  # Docker container (pre-2025)
    "/fs7/sentinel2/tiles",             # host direct
]

BASELINE_CUT_DATE = date(2022, 1, 25)

# 10m bands: read as-is
BANDS_10M = ["B02", "B03", "B04"]
# 20m bands: resample to 10m with bilinear (B8A is Narrow-NIR, NOT B08)
BANDS_20M = ["B8A", "B11", "B12"]

# OMNI_SCL cloud values to mask
OMNI_SCL_CLOUD_VALUES = {1, 2, 3}   # Thick Cloud, Thin Cloud, Cloud Shadow
# Standard SCL fallback cloud values
SCL_CLOUD_VALUES = {1, 2, 3, 8, 9}


# ─────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────

@dataclass
class SceneInfo:
    """Metadata for one source scene (pre+post pair with label)."""
    scene_id: str
    category: str
    pre_tci: Path
    post_tci: Path
    label_path: Path
    post_date: Optional[date]
    aoi_bounds: Optional[Tuple[float, float, float, float]] = None
    is_aoi_crop: bool = False  # True for GWLBDB2B crops (clip needed)


@dataclass
class ExtractionResult:
    """Paths produced for one scene."""
    scene_id: str
    image_6band: Path          # float32, 6-band
    cloud_mask: Path           # uint8, 1=valid 0=cloud
    label_raw: Path            # int8, {-1, 0, 1}


@dataclass
class SAFECandidate:
    """A SAFE archive scored by quality metadata from L2A_QUALITY.xml."""
    path: Path
    cloud_over_land_pct: float
    nodata_pct: float
    quality_score: float  # 200 - (cloud + nodata), higher = better
    sensing_time: Optional[datetime] = None  # tie-breaker when scores equal


# ─────────────────────────────────────────────────
# SAFE directory helpers
# ─────────────────────────────────────────────────

def _iter_safe_dirs_for_tile(roots: list[str], zone: str, band1: str, band2: str) -> Iterator[Path]:
    """Yield all .SAFE paths under roots/{zone}/{band1}/{band2}/."""
    for root in roots:
        tile_dir = Path(root) / zone / band1 / band2
        if not tile_dir.is_dir():
            continue
        for entry in sorted(tile_dir.iterdir()):
            if entry.suffix == ".SAFE" and entry.is_dir():
                yield entry


# Cache: (root, zone, band1, band2) → list of (safe_name, safe_path)
_SAFE_DIR_CACHE: dict[tuple, list[tuple[str, Path]]] = {}


def _iter_safe_dirs_for_tile_cached(
    roots: list[str], zone: str, band1: str, band2: str,
) -> list[tuple[str, Path]]:
    """Return cached list of (safe_dirname, Path) for a tile grid cell.

    Caches the directory listing so repeated calls for the same tile
    (across scenes) avoid re-scanning network filesystems.
    """
    key = (zone, band1, band2)
    if key in _SAFE_DIR_CACHE:
        return _SAFE_DIR_CACHE[key]

    entries: list[tuple[str, Path]] = []
    for root in roots:
        tile_dir = Path(root) / zone / band1 / band2
        if not tile_dir.is_dir():
            continue
        # os.scandir is faster than Path.iterdir on network FS
        import os
        with os.scandir(str(tile_dir)) as it:
            for de in it:
                if de.name.endswith(".SAFE") and de.is_dir(follow_symlinks=True):
                    entries.append((de.name, Path(de.path)))
    entries.sort(key=lambda x: x[0])
    _SAFE_DIR_CACHE[key] = entries
    return entries


def _parse_safe_date(safe_name: str) -> Optional[date]:
    """Extract acquisition date from SAFE directory name."""
    for part in safe_name.split("_"):
        if len(part) >= 15 and part[8] == "T":
            try:
                return datetime.strptime(part[:8], "%Y%m%d").date()
            except ValueError:
                pass
    return None


def _parse_safe_processing_ts(safe_name: str) -> str:
    """Extract processing timestamp from SAFE dirname for unique caching.

    E.g. ``S2C_MSIL2A_..._T47PRS_20250102T063551.SAFE`` → ``T063551``.
    Looks for the last ``YYYYMMDDThhmmss`` token and returns the time part.
    """
    for part in reversed(safe_name.replace(".SAFE", "").split("_")):
        m = re.fullmatch(r"\d{8}(T\d{6})", part)
        if m:
            return m.group(1)
    return ""


def _parse_quality_xml(
    safe_path: Path,
    tile_id: str,
) -> Tuple[float, float]:
    """Read cloud-over-land and nodata percentages from L2A_QUALITY.xml.

    Returns ``(cloud_over_land_pct, nodata_pct)``.
    Falls back to ``(100.0, 100.0)`` on any error so the SAFE scores
    poorly but is not silently dropped.
    """
    try:
        granule_root = safe_path / "GRANULE"
        if not granule_root.is_dir():
            return 100.0, 100.0
        granules = [g for g in granule_root.iterdir() if g.is_dir()]
        if not granules:
            return 100.0, 100.0
        chosen = next(
            (g for g in granules if tile_id in g.name), granules[0],
        )
        quality_xml = chosen / "QI_DATA" / "L2A_QUALITY.xml"
        if not quality_xml.exists():
            logger.debug("L2A_QUALITY.xml not found in %s", chosen)
            return 100.0, 100.0

        tree = ET.parse(quality_xml)
        root = tree.getroot()

        cloud_pct = 100.0
        nodata_pct = 100.0

        # Iterate all <value> elements regardless of XML namespace
        for value_el in root.iter():
            if not value_el.tag.endswith("}value") and value_el.tag != "value":
                continue
            name = value_el.get("name", "")
            text = (value_el.text or "").strip()
            if not text:
                continue
            if name == "CLOUDY_PIXEL_OVER_LAND_PERCENTAGE":
                cloud_pct = float(text)
            elif name == "NODATA_PIXEL_PERCENTAGE":
                nodata_pct = float(text)

        return cloud_pct, nodata_pct
    except Exception as exc:
        logger.warning(
            "Failed to parse L2A_QUALITY.xml in %s: %s", safe_path, exc,
        )
        return 100.0, 100.0


def _parse_sensing_time(safe_path: Path) -> Optional[datetime]:
    """Extract sensing start time from MTD_MSIL2A.xml (or MTD_MSIL1C.xml).

    Reads <PRODUCT_START_TIME> from the metadata XML.
    Returns None on any error so the candidate is not dropped.
    """
    for xml_name in ("MTD_MSIL2A.xml", "MTD_MSIL1C.xml"):
        xml_path = safe_path / xml_name
        if not xml_path.exists():
            continue
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
            for el in root.iter():
                if el.tag.endswith("PRODUCT_START_TIME") or el.tag == "PRODUCT_START_TIME":
                    text = (el.text or "").strip()
                    if text:
                        # Format: 2025-01-25T03:15:49.024Z
                        text = text.rstrip("Z")
                        return datetime.fromisoformat(text)
        except Exception as exc:
            logger.debug("Failed to parse sensing time from %s: %s", xml_path, exc)
    return None


def retrieve_all_safe_candidates(
    tile_id: str,
    target_date: date,
    date_tolerance_days: int = 1,
) -> List[SAFECandidate]:
    """Find all matching SAFEs for a tile+date window, scored by quality.

    Returns a list sorted by ``quality_score`` (descending, best first).
    SAFEs with ``cloud_over_land_pct == 100`` are filtered out.

    Uses a cached directory listing so repeated calls for the same tile
    (common when multiple scenes share MGRS tiles) are near-instant.
    """
    if len(tile_id) < 5:
        logger.warning("Invalid tile_id: %s", tile_id)
        return []

    zone = tile_id[1:3]
    band1 = tile_id[3]
    band2 = tile_id[4:]

    roots = SENTINEL2_ROOTS_NEW + SENTINEL2_ROOTS_OLD

    window_start = target_date - timedelta(days=date_tolerance_days)
    window_end = target_date + timedelta(days=date_tolerance_days)

    # Use cached listing — avoids re-scanning network FS for same tile
    all_entries = _iter_safe_dirs_for_tile_cached(roots, zone, band1, band2)

    candidates: List[SAFECandidate] = []
    seen_names: set = set()
    for safe_name, safe_path in all_entries:
        if safe_name in seen_names:
            continue
        seen_names.add(safe_name)

        # Fast date filter from filename (no I/O needed)
        acq_date = _parse_safe_date(safe_name)
        if acq_date is None:
            continue
        if not (window_start <= acq_date <= window_end):
            continue

        # Only parse XML for date-matched SAFEs (expensive I/O)
        cloud_pct, nodata_pct = _parse_quality_xml(safe_path, tile_id)

        if cloud_pct >= 100.0:
            logger.info(
                "Rejecting SAFE (100%% cloud over land): %s",
                safe_name,
            )
            continue

        quality_score = 200.0 - (cloud_pct + nodata_pct)
        sensing_time = _parse_sensing_time(safe_path)
        candidates.append(SAFECandidate(
            path=safe_path,
            cloud_over_land_pct=cloud_pct,
            nodata_pct=nodata_pct,
            quality_score=quality_score,
            sensing_time=sensing_time,
        ))

    # Sort by quality_score DESC, then sensing_time DESC (tie-breaker)
    epoch = datetime(1970, 1, 1)
    candidates.sort(
        key=lambda c: (c.quality_score, c.sensing_time or epoch),
        reverse=True,
    )

    for i, c in enumerate(candidates):
        time_str = c.sensing_time.isoformat() if c.sensing_time else "N/A"
        marker = " ← BEST" if i == 0 else ""
        logger.info(
            "SAFE candidate: %s  cloud=%.1f%%  nodata=%.1f%%  score=%.1f  time=%s%s",
            c.path.name, c.cloud_over_land_pct, c.nodata_pct,
            c.quality_score, time_str, marker,
        )

    return candidates


def calculate_aoi_and_date(scene_dir: Path, label_path: Path, post_tci: Path) -> Tuple[Optional[gpd.GeoDataFrame], Optional[date]]:
    """
    Extract acquisition date and calculate spatial AOI from label or TCI.
    Returns (aoi_gdf, post_date)
    """
    post_date = None
    
    # Try getting date from filename pattern first
    # Pattern A/E: T47PRS_20250125_TCI_10m...
    name = post_tci.stem
    m1 = re.search(r"_(\d{8})(?:T\d{6})?_TCI_10m", name)
    if m1:
        try:
            post_date = datetime.strptime(m1.group(1), "%Y%m%d").date()
        except ValueError:
            pass
            
    # Pattern B: S2A_T47PRS_20250214...
    if not post_date:
        m2 = re.search(r"_(\d{8})T\d{6}_TCI_10m", name)
        if m2:
            try:
                post_date = datetime.strptime(m2.group(1), "%Y%m%d").date()
            except ValueError:
                pass
                
    # Pattern D: scene dirname T47PRS_20250209_20250214_1  (GWLBDB2B R1/R2)
    if not post_date and scene_dir:
        m3 = re.match(r"^(?:T\d{2}[A-Z]{3})_(\d{8})_(\d{8})_\d+$", scene_dir.name)
        if m3:
            try:
                post_date = datetime.strptime(m3.group(2), "%Y%m%d").date()
            except ValueError:
                pass

    # Pattern C: scene dirname {PlaceName}_{YYYYMMDD}_{YYYYMMDD}  (GWLBDB2B R3)
    #   e.g. Khonkaen_20260102_20260105 → post_date = 20260105
    if not post_date and scene_dir:
        m4 = re.search(r"_(\d{8})_(\d{8})$", scene_dir.name)
        if m4:
            try:
                post_date = datetime.strptime(m4.group(2), "%Y%m%d").date()
            except ValueError:
                pass

    # Fallback: extract last YYYYMMDD from TCI filename (e.g. khonkaen_20260105.tif)
    if not post_date:
        m5 = re.search(r"(\d{8})", name)
        if m5:
            try:
                post_date = datetime.strptime(m5.group(1), "%Y%m%d").date()
            except ValueError:
                pass
                
    # Load AOI from label path
    aoi_gdf = None
    if label_path.exists():
        layer = "polygons" if label_path.suffix.lower() == ".gpkg" else None
        try:
            if layer:
                aoi_gdf = gpd.read_file(label_path, layer=layer)
            else:
                aoi_gdf = gpd.read_file(label_path)
            # Ensure it has a CRS, if not default to WGS84 for safety (though usually not the case)
            if aoi_gdf.crs is None:
                aoi_gdf.set_crs(epsg=4326, inplace=True)
        except Exception as e:
            logger.error("Failed to read label path to calculate AOI: %s", e)
    elif post_tci.exists():
        # Fallback to TCI bounds
        from shapely.geometry import box
        try:
            with rasterio.open(post_tci) as src:
                bounds = src.bounds
                crs = src.crs
                aoi_gdf = gpd.GeoDataFrame({"geometry": [box(*bounds)]}, crs=crs)
        except Exception as e:
            logger.error("Failed to read TCI to calculate AOI bounds: %s", e)

    # Normalise to WGS84 so that aoi_gdf.total_bounds is always in lon/lat
    if aoi_gdf is not None and not aoi_gdf.empty:
        try:
            aoi_gdf = aoi_gdf.to_crs(epsg=4326)
        except Exception as e:
            logger.warning("Could not reproject AOI to EPSG:4326: %s", e)

    return aoi_gdf, post_date
    

def get_tiles_from_aoi(aoi_gdf: gpd.GeoDataFrame, mgrs_grid_path: str = "/workspaces/fs1/tor_project/burnscars_models_sugarcane/data/boundaries/sentinel_2_index_shapefile.parquet") -> List[str]:
    """
    Intersect AOI with MGRS grid to get overlapping tile IDs.
    Similar to get_tiles_in_aoi from aoi_utils.
    """
    if aoi_gdf is None or aoi_gdf.empty:
        return []
        
    try:
        s2_grid = gpd.read_parquet(mgrs_grid_path)
        aoi_proj = aoi_gdf.to_crs(s2_grid.crs)
        joined = gpd.sjoin(s2_grid, aoi_proj, how='inner', predicate='intersects')
        
        tile_column = None
        for col in ['Name', 'TILE_ID', 'name', 'tile_id', 'tile', 'Tile']:
            if col in joined.columns:
                tile_column = col
                break
                
        if not tile_column:
            logger.warning("Could not find tile ID column in MGRS grid.")
            return []
            
        tiles = joined[tile_column].unique().tolist()
        tiles = [f"T{tile}" if not tile.startswith('T') else tile for tile in tiles]
        return sorted(tiles)
    except Exception as e:
        logger.error("Failed to get tiles from AOI: %s", e)
        return []


def fallback_retrieve_sentinel2_local(
    tile_id: str,
    target_date: date,
    date_tolerance_days: int = 1,
) -> Optional[Path]:
    """
    Fallback directory lookup for matching SAFE archive using zone and tile identifiers.
    """
    if len(tile_id) < 5:
        logger.warning("Invalid tile_id: %s", tile_id)
        return None

    zone = tile_id[1:3]
    band1 = tile_id[3]
    band2 = tile_id[4:]

    # Choose roots: always search both (fs2 first for recency)
    roots = SENTINEL2_ROOTS_NEW + SENTINEL2_ROOTS_OLD

    window_start = target_date - timedelta(days=date_tolerance_days)
    window_end = target_date + timedelta(days=date_tolerance_days)

    for safe_path in _iter_safe_dirs_for_tile(roots, zone, band1, band2):
        acq_date = _parse_safe_date(safe_path.name)
        if acq_date is None:
            continue
        if window_start <= acq_date <= window_end:
            logger.info("Matched SAFE: %s  (target=%s)", safe_path.name, target_date)
            return safe_path

    logger.warning("No SAFE found for tile=%s date=%s (±%dd)", tile_id, target_date, date_tolerance_days)
    return None


# ─────────────────────────────────────────────────
# Band file helpers
# ─────────────────────────────────────────────────

def _find_band_file(granule_img_dir: Path, band: str, resolution: str) -> Optional[Path]:
    """Glob for a band file in IMG_DATA/R{res}m/."""
    pattern = str(granule_img_dir / f"R{resolution}m" / f"*_{band}_{resolution}m.jp2")
    hits = glob.glob(pattern)
    if hits:
        return Path(sorted(hits)[0])
    return None


def _find_omni_scl(granule_img_dir: Path) -> Optional[Path]:
    """Search for OMNI_SCL: .tif first, then .jp2."""
    for ext in ("tif", "jp2"):
        pattern = str(granule_img_dir / "R20m" / f"*_OMNI_SCL_20m.{ext}")
        hits = glob.glob(pattern)
        if hits:
            return Path(sorted(hits)[0])
    return None


def _find_scl(granule_img_dir: Path) -> Optional[Path]:
    """Search for standard SCL fallback."""
    pattern = str(granule_img_dir / "R20m" / "*_SCL_20m.jp2")
    hits = glob.glob(pattern)
    if hits:
        return Path(sorted(hits)[0])
    return None


def _get_granule_img_dir(safe_path: Path, tile_id: str) -> Optional[Path]:
    """Return the IMG_DATA directory of the correct granule."""
    granule_root = safe_path / "GRANULE"
    if not granule_root.is_dir():
        return None
    granules = [g for g in granule_root.iterdir() if g.is_dir()]
    if not granules:
        return None
    # Prefer granule whose name contains tile_id
    chosen = next((g for g in granules if tile_id in g.name), granules[0])
    return chosen / "IMG_DATA"


# ─────────────────────────────────────────────────
# Baseline correction
# ─────────────────────────────────────────────────

def apply_baseline_correction(
    arr: np.ndarray,
    acq_date: date,
) -> np.ndarray:
    """
    Convert DN to surface reflectance.

    For acquisitions after 2022-01-25:
        reflectance = (DN - 1000) / 10000.0
    Otherwise:
        reflectance = DN / 10000.0

    DN=0 pixels and reflectance exactly -0.1 → NaN (instrument nodata).
    """
    arr = arr.astype(np.float32)
    offset = -1000.0 if acq_date > BASELINE_CUT_DATE else 0.0
    # Mark DN=0 as nodata before offsetting
    zero_mask = arr == 0.0
    arr = (arr + offset) / 10000.0
    arr[zero_mask] = np.nan
    arr[arr == -0.1] = np.nan
    return arr


# ─────────────────────────────────────────────────
# Main converter class
# ─────────────────────────────────────────────────

class Sentinel2ToPrithviConverter:
    """
    Extract 6-band surface-reflectance GeoTIFF and cloud mask from a SAFE archive.

    Attributes:
        output_dir (Path): Where to write intermediate files.
        target_shape (tuple): (height, width) of the target 10m grid.
            If None, uses the native 10980×10980 full-tile shape.
    """

    def __init__(
        self,
        output_dir: Path,
        target_shape: Optional[Tuple[int, int]] = None,
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.target_shape = target_shape

    # ── 6-band extraction ──────────────────────────

    def extract_6bands(
        self,
        safe_path: Path,
        scene: "SceneInfo",
        tile_id: str,
        label_path: Optional[Path] = None,
        overwrite: bool = False,
        safe_suffix: str = "",
    ) -> Path:
        """
        Extract 6 bands from SAFE archive → float32 GeoTIFF clipped to label extent.

        Uses a two-step caching strategy (doc §3.3):
          1. Full-tile extraction → {tile_id}_{YYYYMMDD}_{proc_ts}_6bands.tif
          2. Clip to label AOI   → {scene_id}_{tile_id}{suffix}_6bands_clip.tif

        Args:
            safe_suffix: Disambiguator for duplicate SAFEs (e.g. "_0", "_1").
                Empty string for single candidates.

        Returns the clipped output path (or full-tile path if no clipping needed).
        """
        date_str = (
            scene.post_date.strftime("%Y%m%d") if scene.post_date else "00000000"
        )

        # Include processing timestamp so duplicate SAFEs get separate caches
        proc_ts = _parse_safe_processing_ts(safe_path.name)
        ts_part = f"_{proc_ts}" if proc_ts else ""

        full_tile_path = (
            self.output_dir / f"{tile_id}_{date_str}{ts_part}_6bands.tif"
        )
        clip_path = (
            self.output_dir
            / f"{scene.scene_id}_{tile_id}{safe_suffix}_6bands_clip.tif"
        )

        # ── Check clipped cache first ──
        if clip_path.exists() and not overwrite:
            logger.info("Cache hit (clip): %s", clip_path)
            return clip_path

        # ── Step 1: extract full tile (or reuse cache) ──
        if full_tile_path.exists() and not overwrite:
            logger.info("Full-tile cache hit: %s", full_tile_path)
            with rasterio.open(full_tile_path) as src:
                bands_data = [src.read(i + 1) for i in range(src.count)]
                profile = src.profile.copy()
        else:
            bands_data, profile = self._extract_bands_from_safe(
                safe_path, tile_id, scene.post_date,
            )
            # Write full-tile cache
            self._write_6band_tif(full_tile_path, bands_data, profile)
            logger.info(
                "Wrote full-tile cache (%dx%d): %s",
                profile["height"], profile["width"], full_tile_path,
            )

        # ── Step 2: clip to label AOI extent ──
        if label_path is not None and Path(label_path).exists():
            bands_data, profile = self._clip_to_label_extent(
                bands_data, profile, label_path,
            )
        elif scene.is_aoi_crop and scene.post_tci.exists():
            bands_data, profile = self._clip_to_tci(
                bands_data, profile, scene.post_tci,
            )

        # Write clipped output
        self._write_6band_tif(clip_path, bands_data, profile)
        logger.info(
            "Wrote 6-band clip (%dx%d): %s",
            profile["height"], profile["width"], clip_path,
        )
        return clip_path

    def _extract_bands_from_safe(
        self,
        safe_path: Path,
        tile_id: str,
        post_date: Optional[date],
    ) -> Tuple[List[np.ndarray], dict]:
        """Read 6 bands from a SAFE archive, apply baseline correction."""
        img_dir = _get_granule_img_dir(safe_path, tile_id)
        if img_dir is None:
            raise FileNotFoundError(f"No GRANULE/IMG_DATA in {safe_path}")

        acq_date = post_date or date.today()

        # ── Read 10 m bands ──
        bands_data: List[np.ndarray] = []
        profile = None

        for band in BANDS_10M:
            band_file = _find_band_file(img_dir, band, "10")
            if band_file is None:
                raise FileNotFoundError(f"Band {band} not found in {img_dir}")
            with rasterio.open(band_file) as src:
                arr = src.read(1).astype(np.float32)
                arr = apply_baseline_correction(arr, acq_date)
                if self.target_shape is not None and arr.shape != self.target_shape:
                    arr = self._resample_array(
                        src, arr, self.target_shape, Resampling.bilinear,
                    )
                bands_data.append(arr)
                if profile is None:
                    profile = src.profile.copy()
                    if self.target_shape:
                        h, w = self.target_shape
                        profile.update(height=h, width=w)

        # ── Read 20 m bands, resample to 10 m ──
        ref_shape = (profile["height"], profile["width"])

        for band in BANDS_20M:
            band_file = _find_band_file(img_dir, band, "20")
            if band_file is None:
                raise FileNotFoundError(f"Band {band} not found in {img_dir}")
            with rasterio.open(band_file) as src:
                arr = self._read_and_resample(
                    src, target_shape=ref_shape, resampling=Resampling.bilinear,
                )
                arr = apply_baseline_correction(arr, acq_date)
                bands_data.append(arr)

        return bands_data, profile

    @staticmethod
    def _write_6band_tif(
        out_path: Path,
        bands_data: List[np.ndarray],
        profile: dict,
    ) -> None:
        """Write a 6-band float32 GeoTIFF with LZW compression."""
        p = profile.copy()
        p.update(
            driver="GTiff",
            count=6,
            dtype="float32",
            nodata=np.nan,
            compress="lzw",
            predictor=3,
        )
        stack = np.stack(bands_data, axis=0)  # (6, H, W)
        with rasterio.open(out_path, "w", **p) as dst:
            dst.write(stack)

    # ── Cloud mask extraction ──────────────────────

    def extract_cloud_mask(
        self,
        safe_path: Path,
        scene: "SceneInfo",
        tile_id: str,
        ref_shape: Tuple[int, int],
        ref_transform: Affine,
        ref_crs,
        label_path: Optional[Path] = None,
        overwrite: bool = False,
        safe_suffix: str = "",
    ) -> Path:
        """
        Extract OMNI_SCL (or SCL fallback) → binary uint8 cloud mask.

        Output is already aligned to the clipped image grid (same extent as
        the 6-band file produced by extract_6bands).
        Resampled with nearest-neighbour (preserves discrete SCL classes).

        Args:
            safe_suffix: Disambiguator for duplicate SAFEs (e.g. "_0", "_1").

        Returns the output path.
        """
        out_path = (
            self.output_dir
            / f"{scene.scene_id}_{tile_id}{safe_suffix}_cloud_mask.tif"
        )

        if out_path.exists() and not overwrite:
            return out_path

        img_dir = _get_granule_img_dir(safe_path, tile_id)
        if img_dir is None:
            raise FileNotFoundError(f"No GRANULE/IMG_DATA found in {safe_path}")

        # Prefer OMNI_SCL, fallback to SCL
        cloud_file = _find_omni_scl(img_dir)
        if cloud_file is not None:
            cloud_values = OMNI_SCL_CLOUD_VALUES
            logger.info("Using OMNI_SCL: %s", cloud_file)
        else:
            cloud_file = _find_scl(img_dir)
            cloud_values = SCL_CLOUD_VALUES
            if cloud_file is not None:
                logger.warning("OMNI_SCL absent, falling back to SCL: %s", cloud_file)
            else:
                logger.error("No SCL or OMNI_SCL found in %s — all pixels treated as valid", img_dir)
                valid_mask = np.ones(ref_shape, dtype=np.uint8)
                self._write_cloud_mask(out_path, valid_mask, ref_shape, ref_transform, ref_crs)
                return out_path

        # Read SCL at native resolution (preserves spatial info)
        with rasterio.open(cloud_file) as src:
            scl_native = src.read(1)
            scl_transform = src.transform
            scl_crs = src.crs

        # Build validity mask at native resolution: 1=valid, 0=cloud/shadow
        valid_native = np.ones(scl_native.shape, dtype=np.uint8)
        for v in cloud_values:
            valid_native[scl_native == v] = 0

        # Reproject to match the clipped 6-band grid exactly
        valid_mask = np.zeros(ref_shape, dtype=np.uint8)
        rio_reproject(
            source=valid_native,
            destination=valid_mask,
            src_transform=scl_transform,
            src_crs=scl_crs,
            dst_transform=ref_transform,
            dst_crs=ref_crs,
            resampling=Resampling.nearest,
        )

        self._write_cloud_mask(out_path, valid_mask, ref_shape, ref_transform, ref_crs)
        logger.info("Wrote cloud mask (%dx%d): %s", ref_shape[0], ref_shape[1], out_path)
        return out_path

    # ── Internal helpers ───────────────────────────

    @staticmethod
    def _read_and_resample(
        src: rasterio.DatasetReader,
        target_shape: Tuple[int, int],
        resampling: Resampling = Resampling.bilinear,
    ) -> np.ndarray:
        """Read a single-band raster, resampled to target_shape."""
        h, w = target_shape
        return src.read(
            1,
            out_shape=(h, w),
            resampling=resampling,
        ).astype(np.float32)

    @staticmethod
    def _resample_array(
        src: rasterio.DatasetReader,
        arr: np.ndarray,
        target_shape: Tuple[int, int],
        resampling: Resampling,
    ) -> np.ndarray:
        """Resample an already-read array to target_shape (re-opens to get correct meta)."""
        h, w = target_shape
        return src.read(
            1,
            out_shape=(h, w),
            resampling=resampling,
        ).astype(np.float32)

    @staticmethod
    def _clip_to_label_extent(
        bands_data: List[np.ndarray],
        profile: dict,
        label_path: Path,
    ) -> Tuple[List[np.ndarray], dict]:
        """
        Clip a band stack to the bounding box of a vector label file.

        Reads all features from the vector, reprojects to the raster CRS,
        then clips each band array to the bbox.

        Args:
            bands_data: List of 2-D arrays (H, W) at 10m resolution.
            profile: rasterio profile dict (must have 'transform', 'height', 'width', 'crs').
            label_path: Path to .shp or .gpkg label file.

        Returns:
            (clipped_bands, updated_profile)
        """
        from rasterio.transform import rowcol

        gdf = gpd.read_file(str(label_path))
        raster_crs = profile.get("crs")
        if raster_crs is not None and gdf.crs is not None and str(gdf.crs) != str(raster_crs):
            gdf = gdf.to_crs(raster_crs)

        minx, miny, maxx, maxy = gdf.total_bounds

        transform = profile["transform"]
        height    = profile["height"]
        width     = profile["width"]

        # Top-left and bottom-right in pixel coords
        row_top,  col_left  = rowcol(transform, minx, maxy)
        row_bot,  col_right = rowcol(transform, maxx, miny)

        col_off = max(0, int(col_left))
        row_off = max(0, int(row_top))
        col_end = min(width,  int(col_right) + 1)
        row_end = min(height, int(row_bot)   + 1)

        if row_off >= row_end or col_off >= col_end:
            logger.warning(
                "Label extent does not overlap raster grid — returning full tile. "
                "label_path=%s  minx=%.1f miny=%.1f maxx=%.1f maxy=%.1f",
                label_path, minx, miny, maxx, maxy,
            )
            return bands_data, profile

        clipped = [b[row_off:row_end, col_off:col_end] for b in bands_data]
        new_transform = transform * Affine.translation(col_off, row_off)

        new_profile = profile.copy()
        new_profile.update(
            height=row_end - row_off,
            width=col_end  - col_off,
            transform=new_transform,
        )
        logger.debug(
            "Clipped to label extent: rows %d:%d  cols %d:%d  → (%d×%d)",
            row_off, row_end, col_off, col_end,
            row_end - row_off, col_end - col_off,
        )
        return clipped, new_profile

    @staticmethod
    def _clip_to_tci(
        bands_data: List[np.ndarray],
        profile: dict,
        tci_path: Path,
    ) -> Tuple[List[np.ndarray], dict]:
        """Clip band stack to TCI spatial extent (legacy fallback)."""
        from rasterio.transform import rowcol

        with rasterio.open(tci_path) as tci:
            tci_bounds = tci.bounds

        transform = profile["transform"]
        height = profile["height"]
        width  = profile["width"]

        row_off_f, col_off_f = rowcol(transform, tci_bounds.left, tci_bounds.top)
        row_end_f, col_end_f = rowcol(transform, tci_bounds.right, tci_bounds.bottom)

        col_off = max(0, int(col_off_f))
        row_off = max(0, int(row_off_f))
        col_end = min(width,  int(col_end_f) + 1)
        row_end = min(height, int(row_end_f) + 1)

        clipped = [b[row_off:row_end, col_off:col_end] for b in bands_data]
        new_transform = transform * Affine.translation(col_off, row_off)
        new_profile = profile.copy()
        new_profile.update(height=row_end - row_off, width=col_end - col_off, transform=new_transform)
        return clipped, new_profile

    @staticmethod
    def _clip_mask_to_tci(
        mask: np.ndarray,
        transform: Affine,
        crs,
        tci_path: Path,
    ) -> np.ndarray:
        """Clip a 2-D mask array to TCI extent."""
        with rasterio.open(tci_path) as tci:
            bounds = tci.bounds

        from rasterio.transform import rowcol
        h, w = mask.shape
        row_off_f, col_off_f = rowcol(transform, bounds.left, bounds.top)
        row_end_f, col_end_f = rowcol(transform, bounds.right, bounds.bottom)
        col_off = max(0, int(col_off_f))
        row_off = max(0, int(row_off_f))
        col_end = min(w,  int(col_end_f) + 1)
        row_end = min(h,  int(row_end_f) + 1)
        return mask[row_off:row_end, col_off:col_end]

    @staticmethod
    def _write_cloud_mask(
        out_path: Path,
        valid_mask: np.ndarray,
        ref_shape: Tuple[int, int],
        ref_transform: Affine,
        ref_crs,
    ) -> None:
        """Write binary uint8 cloud mask (1=valid, 0=cloud) to GeoTIFF."""
        h, w = ref_shape
        profile = {
            "driver": "GTiff",
            "count": 1,
            "dtype": "uint8",
            "height": h,
            "width": w,
            "transform": ref_transform,
            "crs": ref_crs,
            "nodata": None,
            "compress": "lzw",
        }
        with rasterio.open(out_path, "w", **profile) as dst:
            dst.write(valid_mask[np.newaxis, :, :])

    def extract_cloud_in_memory(
        self,
        safe_path: Path,
        tile_id: str,
        ref_shape: Tuple[int, int],
        ref_transform: Affine,
        ref_crs,
    ) -> np.ndarray:
        """Extract cloud mask from SAFE as numpy array (no disk I/O).

        Returns uint8 array (1=valid, 0=cloud/shadow).
        """
        img_dir = _get_granule_img_dir(safe_path, tile_id)
        if img_dir is None:
            logger.warning("No IMG_DATA in %s — all pixels valid", safe_path)
            return np.ones(ref_shape, dtype=np.uint8)

        cloud_file = _find_omni_scl(img_dir)
        if cloud_file is not None:
            cloud_values = OMNI_SCL_CLOUD_VALUES
            logger.info("Using OMNI_SCL: %s", cloud_file)
        else:
            cloud_file = _find_scl(img_dir)
            cloud_values = SCL_CLOUD_VALUES
            if cloud_file is not None:
                logger.warning("OMNI_SCL absent, fallback to SCL: %s", cloud_file)
            else:
                logger.warning("No SCL found in %s — all pixels valid", img_dir)
                return np.ones(ref_shape, dtype=np.uint8)

        with rasterio.open(cloud_file) as src:
            scl_native = src.read(1)
            scl_transform = src.transform
            scl_crs = src.crs

        valid_native = np.ones(scl_native.shape, dtype=np.uint8)
        for v in cloud_values:
            valid_native[scl_native == v] = 0

        valid_mask = np.zeros(ref_shape, dtype=np.uint8)
        rio_reproject(
            source=valid_native,
            destination=valid_mask,
            src_transform=scl_transform,
            src_crs=scl_crs,
            dst_transform=ref_transform,
            dst_crs=ref_crs,
            resampling=Resampling.nearest,
        )
        return valid_mask


# ─────────────────────────────────────────────────
# Padding helper (for golden survey small AOI)
# ─────────────────────────────────────────────────

def pad_raster_in_memory(
    raster_data: np.ndarray,
    profile: dict,
    min_width: int,
    min_height: int,
    nodata_value: float = np.nan,
) -> Tuple[np.ndarray, dict]:
    """Pad raster in-memory to minimum size with centered padding.

    Args:
        raster_data: Raster array (bands, height, width) or (height, width) for single band.
        profile: Rasterio profile with transform.
        min_width: Minimum width after padding.
        min_height: Minimum height after padding.
        nodata_value: Fill value (np.nan for images, -1 for labels).

    Returns:
        (padded_data, updated_profile)
    """
    # Handle both 2D (single band) and 3D (multi-band) arrays
    if raster_data.ndim == 2:
        bands = 1
        height, width = raster_data.shape
        data_3d = raster_data[np.newaxis, :, :]
    else:
        bands, height, width = raster_data.shape
        data_3d = raster_data

    # No padding needed
    if width >= min_width and height >= min_height:
        return raster_data, profile

    # Calculate padding (centered)
    pad_width = max(0, min_width - width)
    pad_height = max(0, min_height - height)

    pad_left = pad_width // 2
    pad_right = pad_width - pad_left
    pad_top = pad_height // 2
    pad_bottom = pad_height - pad_top

    # Pad each band
    padded = np.full(
        (bands, min_height, min_width),
        nodata_value,
        dtype=data_3d.dtype,
    )

    # Place original data in center
    padded[:, pad_top:pad_top + height, pad_left:pad_left + width] = data_3d

    # Update transform (shift origin)
    old_transform = profile["transform"]
    new_transform = Affine.translation(
        old_transform.a * -pad_left,
        old_transform.e * -pad_top,
    ) * old_transform

    updated_profile = profile.copy()
    updated_profile.update({
        "transform": new_transform,
        "width": min_width,
        "height": min_height,
    })

    # Return in same format as input (2D or 3D)
    if raster_data.ndim == 2:
        return padded[0], updated_profile
    return padded, updated_profile


# ─────────────────────────────────────────────────
# Band-file pipeline (reads from sugarcane output)
# ─────────────────────────────────────────────────

def process_scene_from_bands(
    scene_id: str,
    bands_dir: Path,
    output_dir: Path,
    label_path: Optional[Path] = None,
    tci_path: Optional[Path] = None,
    is_aoi_crop: bool = False,
    chip_size: int = 256,
    enable_padding: bool = True,
) -> Tuple[Path, Path]:
    """Process a scene using pre-generated band files from sugarcane project.

    Reads 6 separate band GeoTIFFs (b2, b3, b4, b8a, b11, b12) and
    omni_scl cloud mask, clips to AOI extent derived from label polygons
    or TCI, and writes a single 6-band cached GeoTIFF plus cloud mask.

    Cloud mask logic:
        1. Read omni_scl_*.tif if present (values: 0=clear, 1/2/3=cloud/shadow)
        2. Combine with instrument nodata (all-NaN bands)
        3. Fallback to instrument-nodata-only if omni_scl is absent

    Args:
        scene_id: Unique scene identifier for output filenames.
        bands_dir: Directory containing band files (b2_*.tif, etc.).
        output_dir: Directory for final output files.
        label_path: Optional vector label file for AOI clipping.
        tci_path: Optional TCI raster for AOI clipping (fallback).
        is_aoi_crop: Whether scene needs AOI clipping.
        chip_size: Target chip size for padding threshold (default: 256).
        enable_padding: Enable auto-padding for small AOI (default: True).

    Returns:
        (final_image_path, final_cloud_path)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    final_image = output_dir / f"{scene_id}_final.tif"
    final_cloud = output_dir / f"{scene_id}_final_cloud.tif"

    # Cache check
    if final_image.exists() and final_cloud.exists():
        logger.info("Cache hit: %s", final_image)
        return final_image, final_cloud

    bands_dir = Path(bands_dir)
    required_bands = ["b2", "b3", "b4", "b8a", "b11", "b12"]

    # Read 6 bands from separate files
    bands_data: List[np.ndarray] = []
    profile = None
    for band_name in required_bands:
        matches = list(bands_dir.glob(f"{band_name}_*.tif"))
        if not matches:
            raise FileNotFoundError(
                f"Band '{band_name}' not found in {bands_dir}. "
                f"Expected pattern: {band_name}_*.tif"
            )
        with rasterio.open(matches[0]) as src:
            band_data = src.read(1).astype(np.float32)
            if profile is None:
                profile = src.profile.copy()
                profile.update(dtype="float32", count=6, nodata=np.nan)
        bands_data.append(band_data)

    logger.info(
        "Read 6 bands from %s (%dx%d)",
        bands_dir, profile["height"], profile["width"],
    )

    # Read OMNI_SCL cloud mask if available
    scl_matches = list(bands_dir.glob("omni_scl_*.tif"))
    if scl_matches:
        with rasterio.open(scl_matches[0]) as src:
            omni_scl = src.read(1)
        # OMNI_SCL: 0=clear, 1=thick cloud, 2=thin cloud, 3=cloud shadow
        scl_cloud = np.isin(omni_scl, list(OMNI_SCL_CLOUD_VALUES))
        logger.info(
            "Read OMNI_SCL from %s (cloud %.1f%%)",
            scl_matches[0].name,
            100 * scl_cloud.sum() / scl_cloud.size,
        )
    else:
        scl_cloud = None
        logger.warning("No omni_scl in %s — using instrument nodata only", bands_dir)

    # Clip to AOI using label extent or TCI
    # Include scl_cloud in the clip so all arrays share the same window
    converter = Sentinel2ToPrithviConverter(output_dir=output_dir)
    if scl_cloud is not None:
        all_arrays = bands_data + [scl_cloud.astype(np.float32)]
    else:
        all_arrays = bands_data

    if label_path is not None and Path(label_path).exists():
        all_arrays, profile = converter._clip_to_label_extent(
            all_arrays, profile, label_path,
        )
    elif is_aoi_crop and tci_path is not None and Path(tci_path).exists():
        all_arrays, profile = converter._clip_to_tci(
            all_arrays, profile, tci_path,
        )

    if scl_cloud is not None:
        bands_data = all_arrays[:6]
        scl_cloud = all_arrays[6].astype(bool)
    else:
        bands_data = all_arrays

    # Build cloud mask: 1=valid, 0=invalid (cloud OR instrument nodata)
    stack = np.stack(bands_data, axis=0)  # (6, H, W)
    instrument_nodata = np.all(np.isnan(stack), axis=0)

    if scl_cloud is not None:
        cloud_mask = (~(scl_cloud | instrument_nodata)).astype(np.uint8)
    else:
        cloud_mask = (~instrument_nodata).astype(np.uint8)

    if np.all(cloud_mask == 0):
        raise ValueError(f"All-nodata scene after clipping: {scene_id}")

    cloud_pct = 100 * (cloud_mask == 0).sum() / cloud_mask.size
    valid_pct = 100 * (cloud_mask == 1).sum() / cloud_mask.size
    logger.info(
        "Cloud mask: valid=%.1f%% cloud/nodata=%.1f%%", valid_pct, cloud_pct,
    )

    # Padding for small AOIs
    if enable_padding:
        width = profile["width"]
        height = profile["height"]
        if width < chip_size or height < chip_size:
            logger.info(
                "Padding %dx%d → %dx%d (chip_size=%d)",
                width, height, chip_size, chip_size, chip_size,
            )
            padded_bands, profile = pad_raster_in_memory(
                stack, profile, chip_size, chip_size, nodata_value=np.nan,
            )
            bands_data = [padded_bands[i] for i in range(padded_bands.shape[0])]
            cloud_mask, _ = pad_raster_in_memory(
                cloud_mask, profile, chip_size, chip_size, nodata_value=0,
            )

    # Write final outputs (the ONLY disk writes)
    ref_shape = (profile["height"], profile["width"])
    Sentinel2ToPrithviConverter._write_6band_tif(final_image, bands_data, profile)
    Sentinel2ToPrithviConverter._write_cloud_mask(
        final_cloud, cloud_mask, ref_shape,
        profile["transform"], profile["crs"],
    )
    logger.info(
        "Wrote final: %s (%dx%d)", final_image,
        profile["height"], profile["width"],
    )
    return final_image, final_cloud


# ─────────────────────────────────────────────────
# Main pipeline function (final-cache-only strategy)
# ─────────────────────────────────────────────────

def process_scene_raster(
    scene_id: str,
    post_date: date,
    aoi_bounds: Tuple[float, float, float, float],
    output_dir: Path,
    label_path: Optional[Path] = None,
    tci_path: Optional[Path] = None,
    is_aoi_crop: bool = False,
    chip_size: int = 256,
    enable_padding: bool = True,
) -> Tuple[Path, Path]:
    """Process a scene to produce final 6-band image and cloud mask.

    Implements final-cache-only strategy:
    - If {scene_id}_final.tif exists → return immediately (cache hit).
    - Otherwise: find tiles, select BEST SAFE per tile, extract in-memory,
      merge if multi-tile, clip to AOI, write ONLY final outputs.

    Backward Compatible:
    - Existing callers work without modification.
    - Default values: chip_size=256, enable_padding=True → auto-padding for small AOI.
    - Padding activates when enable_padding=True AND clipped AOI dimensions < chip_size.

    Padding is a General Feature:
    - Applies to ANY AOI (normal or golden survey) when enable_padding=True.
    - Useful for small AOIs that would otherwise produce no chips.
    - Golden survey prefix (GOLDEN_) is handled by caller via rename/move.

    Args:
        scene_id: Unique scene identifier for output filenames.
        post_date: Target acquisition date.
        aoi_bounds: (minx, miny, maxx, maxy) in WGS84.
        output_dir: Directory for final output files.
        label_path: Optional vector label file for AOI clipping.
        tci_path: Optional TCI raster for AOI clipping (fallback).
        is_aoi_crop: Whether scene needs AOI clipping.
        chip_size: Target chip size for padding threshold (default: 256).
        enable_padding: Enable auto-padding for small AOI (default: True).

    Returns:
        (final_image_path, final_cloud_path)

    Raises:
        ValueError: If no valid tiles found for the scene.
    """
    from rasterio.io import MemoryFile
    from rasterio.merge import merge as rio_merge
    from rasterio.warp import calculate_default_transform
    from shapely.geometry import box

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Output filenames (no prefix - caller can rename if needed)
    final_image = output_dir / f"{scene_id}_final.tif"
    final_cloud = output_dir / f"{scene_id}_final_cloud.tif"

    # Cache check
    if final_image.exists() and final_cloud.exists():
        logger.info("Cache hit: %s", final_image)
        return final_image, final_cloud

    # Find MGRS tiles overlapping AOI
    aoi_gdf = gpd.GeoDataFrame(
        {"geometry": [box(*aoi_bounds)]}, crs="EPSG:4326",
    )
    tiles = get_tiles_from_aoi(aoi_gdf)
    if not tiles:
        raise ValueError(f"No MGRS tiles for AOI {aoi_bounds}")

    logger.info(
        "Scene %s: date=%s, tiles=%s", scene_id, post_date, tiles,
    )

    converter = Sentinel2ToPrithviConverter(output_dir=output_dir)

    # Determine clip function to reduce memory (full tile = ~2.7GB)
    def _clip_tile(bands, prof):
        """Clip extracted tile to AOI immediately to free memory."""
        if label_path is not None and Path(label_path).exists():
            return converter._clip_to_label_extent(bands, prof, label_path)
        if is_aoi_crop and tci_path is not None and Path(tci_path).exists():
            return converter._clip_to_tci(bands, prof, tci_path)
        return bands, prof

    # Per-tile extraction (clip immediately to avoid OOM)
    tile_bands = []   # list of (bands_data, profile)
    tile_clouds = []  # list of (cloud_array, profile)

    for tile_id in tiles:
        candidates = retrieve_all_safe_candidates(tile_id, post_date)
        if not candidates:
            logger.warning("No SAFE for tile=%s date=%s, skipping", tile_id, post_date)
            continue

        best = candidates[0]
        logger.info(
            "Selected: %s (score=%.1f, cloud=%.1f%%, nodata=%.1f%%, "
            "time=%s, candidates=%d)",
            best.path.name, best.quality_score,
            best.cloud_over_land_pct, best.nodata_pct,
            best.sensing_time.isoformat() if best.sensing_time else "N/A",
            len(candidates),
        )

        try:
            bands_data, profile = converter._extract_bands_from_safe(
                best.path, tile_id, post_date,
            )
        except FileNotFoundError as exc:
            logger.warning("Band extraction failed for %s: %s", tile_id, exc)
            continue

        # Clip to AOI immediately to free full-tile memory
        orig_profile = profile.copy()
        bands_data, profile = _clip_tile(bands_data, profile)

        # Extract cloud mask at clipped size (not full tile)
        ref_shape = (profile["height"], profile["width"])
        cloud_mask = converter.extract_cloud_in_memory(
            best.path, tile_id,
            ref_shape=ref_shape,
            ref_transform=profile["transform"],
            ref_crs=profile["crs"],
        )

        # Skip all-nodata tiles
        stack = np.stack(bands_data, axis=0)
        if np.all(np.isnan(stack)):
            logger.warning("All-nodata tile %s, skipping", tile_id)
            del stack, bands_data, cloud_mask
            continue
        del stack

        tile_bands.append((bands_data, profile))
        tile_clouds.append((cloud_mask, profile))

    if not tile_bands:
        raise ValueError(f"No valid tiles for scene {scene_id}")

    # Single tile: use directly
    if len(tile_bands) == 1:
        bands_data, profile = tile_bands[0]
        cloud_mask = tile_clouds[0][0]
    else:
        # Multi-tile merge via MemoryFile
        bands_data, profile, cloud_mask = _merge_tiles_in_memory(
            tile_bands, tile_clouds,
        )

    # Padding (general feature - applies to any AOI when enable_padding=True)
    if enable_padding:
        width = profile["width"]
        height = profile["height"]
        if width < chip_size or height < chip_size:
            logger.info(
                "Padding %dx%d → %dx%d (chip_size=%d)",
                width, height, chip_size, chip_size, chip_size,
            )
            # Pad 6-band image
            bands_stack = np.stack(bands_data, axis=0)
            padded_bands, profile = pad_raster_in_memory(
                bands_stack, profile, chip_size, chip_size, nodata_value=np.nan,
            )
            bands_data = [padded_bands[i] for i in range(padded_bands.shape[0])]
            # Pad cloud mask
            cloud_mask, _ = pad_raster_in_memory(
                cloud_mask, profile, chip_size, chip_size, nodata_value=0,
            )

    # Write final outputs (the ONLY disk writes)
    ref_shape = (profile["height"], profile["width"])
    converter._write_6band_tif(final_image, bands_data, profile)
    converter._write_cloud_mask(
        final_cloud, cloud_mask, ref_shape,
        profile["transform"], profile["crs"],
    )
    logger.info(
        "Wrote final: %s (%dx%d)", final_image,
        profile["height"], profile["width"],
    )
    return final_image, final_cloud


def _merge_tiles_in_memory(
    tile_bands: List[Tuple[List[np.ndarray], dict]],
    tile_clouds: List[Tuple[np.ndarray, dict]],
) -> Tuple[List[np.ndarray], dict, np.ndarray]:
    """Merge multiple tiles using rasterio MemoryFile (no disk I/O).

    Returns (merged_bands_list, merged_profile, merged_cloud_mask).
    """
    from rasterio.io import MemoryFile
    from rasterio.merge import merge as rio_merge
    from rasterio.warp import calculate_default_transform, reproject

    # Merge 6-band images
    mem_files = []
    datasets = []
    target_crs = tile_bands[0][1]["crs"]

    for bands_data, profile in tile_bands:
        p = profile.copy()
        p.update(count=6, dtype="float32", driver="GTiff", nodata=np.nan)
        stack = np.stack(bands_data, axis=0)
        mf = MemoryFile()
        with mf.open(**p) as dst:
            dst.write(stack)
        datasets.append(mf.open())
        mem_files.append(mf)

    # Reproject to common CRS if needed
    aligned_datasets = []
    aligned_mem = []
    for ds in datasets:
        if ds.crs == target_crs:
            aligned_datasets.append(ds)
        else:
            transform, width, height = calculate_default_transform(
                ds.crs, target_crs, ds.width, ds.height, *ds.bounds,
            )
            p = ds.profile.copy()
            p.update(crs=target_crs, transform=transform, width=width, height=height)
            mf = MemoryFile()
            with mf.open(**p) as dst_ds:
                for i in range(1, ds.count + 1):
                    reproject(
                        source=rasterio.band(ds, i),
                        destination=rasterio.band(dst_ds, i),
                        src_transform=ds.transform,
                        src_crs=ds.crs,
                        dst_transform=transform,
                        dst_crs=target_crs,
                        resampling=Resampling.bilinear,
                    )
            aligned_datasets.append(mf.open())
            aligned_mem.append(mf)

    merged, merged_transform = rio_merge(aligned_datasets, nodata=np.nan)

    # Clean up image datasets
    for ds in aligned_datasets:
        ds.close()
    for ds in datasets:
        ds.close()
    for mf in mem_files + aligned_mem:
        mf.close()

    # Build merged profile from first tile
    merged_profile = tile_bands[0][1].copy()
    merged_profile.update(
        height=merged.shape[1],
        width=merged.shape[2],
        transform=merged_transform,
        crs=target_crs,
    )

    # Merge cloud masks (method='max': any valid pixel wins)
    cloud_mem = []
    cloud_ds = []
    for cloud_mask, profile in tile_clouds:
        p = profile.copy()
        p.update(count=1, dtype="uint8", driver="GTiff", nodata=0)
        mf = MemoryFile()
        with mf.open(**p) as dst:
            dst.write(cloud_mask[np.newaxis, :, :])
        cloud_ds.append(mf.open())
        cloud_mem.append(mf)

    # Reproject cloud masks to common CRS if needed
    aligned_cloud_ds = []
    aligned_cloud_mem = []
    for ds in cloud_ds:
        if ds.crs == target_crs:
            aligned_cloud_ds.append(ds)
        else:
            transform, width, height = calculate_default_transform(
                ds.crs, target_crs, ds.width, ds.height, *ds.bounds,
            )
            p = ds.profile.copy()
            p.update(crs=target_crs, transform=transform, width=width, height=height)
            mf = MemoryFile()
            with mf.open(**p) as dst_ds:
                reproject(
                    source=rasterio.band(ds, 1),
                    destination=rasterio.band(dst_ds, 1),
                    src_transform=ds.transform,
                    src_crs=ds.crs,
                    dst_transform=transform,
                    dst_crs=target_crs,
                    resampling=Resampling.nearest,
                )
            aligned_cloud_ds.append(mf.open())
            aligned_cloud_mem.append(mf)

    merged_cloud, _ = rio_merge(aligned_cloud_ds, nodata=0, method="max")

    for ds in aligned_cloud_ds:
        ds.close()
    for ds in cloud_ds:
        ds.close()
    for mf in cloud_mem + aligned_cloud_mem:
        mf.close()

    # Convert merged array back to list of 2D arrays
    merged_bands = [merged[i] for i in range(merged.shape[0])]
    merged_cloud_2d = merged_cloud[0]

    return merged_bands, merged_profile, merged_cloud_2d
