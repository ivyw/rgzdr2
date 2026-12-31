"""Exports catalogues generated from host-matched RGZ data."""

import json
import logging
from pathlib import Path

import pandas as pd

from rgz import consensus

logger = logging.getLogger(__name__)

VALID_OUTPUT_FORMATS = ("csv", "hdf5", "parquet")


def generate_catalogues(
    consensus_path: Path,
    out_path_prefix: Path,
    fmt: str = "csv",
) -> None:
    """Generate host and component catalogues.

    The host catalogue is a list of AllWISE host galaxies that were matched
    via consensus to radio islands (c.f. Table 2 in Wong+2024).

    The component catalogue is a list of FIRST radio islands (c.f. Table 1 in
    Wong+2024). Rows containing radio islands associated with AllWISE host
    galaxies map to the corresponding row in the host catalogue.
    """
    logger.info(f"Reading consensus data from: {consensus_path}")

    # Validate format
    fmt = fmt.lower()
    if fmt not in VALID_OUTPUT_FORMATS:
        raise ValueError(
            f"fmt '{fmt}' is not a valid output file format! "
            f"fmt must be one of {', '.join(VALID_OUTPUT_FORMATS)}"
        )

    # Validate output path
    if not out_path_prefix.parent.exists():
        raise FileNotFoundError(f"out_path_prefix '{out_path_prefix}' does not exist!")
    if out_path_prefix.suffix != "":
        raise ValueError(
            f"out_path_prefix '{out_path_prefix}' has suffix "
            f"'{out_path_prefix.suffix}' - this variable must not "
            "contain a file suffix!"
        )

    out_path_host_cat = Path(str(out_path_prefix) + "_hosts").with_suffix(f".{fmt}")
    out_path_component_cat = Path(str(out_path_prefix) + "_components").with_suffix(
        f".{fmt}"
    )

    logger.info(f"Storing output host catalogue in: {out_path_host_cat}")
    logger.info(f"Storing output component catalogue in: {out_path_component_cat}")

    # Load consensus. Each item represents a radio source with a
    # cross-identified host galaxy.
    with open(consensus_path, encoding="utf-8") as f:
        sources = json.load(f)
    df_sources = pd.json_normalize(sources)

    # Create a unique identifier that can be used to cross-match components
    # with sources
    df_sources.insert(0, "source_id", df_sources.index)

    # Component catalogue
    df_components = df_sources.copy().explode("components")
    df_components = df_components.reset_index(drop=True)

    logger.info("Catalogue generation complete!")

    # TODO(hzovaro): rename columns to align with DR1 catalogues
    # TODO(hzovaro): get WISE IDs/coords/colours/mags
    # TODO(hzovaro): get FIRST coords/fluxes

    # Save
    match fmt:
        case "csv":
            df_sources.drop("components", axis=1).to_csv(out_path_host_cat)
            df_components.to_csv(out_path_component_cat)
        case "hdf5":
            df_sources.drop("components", axis=1).to_hdf(
                out_path_host_cat, key="source", mode="w"
            )
            df_components.to_hdf(out_path_component_cat, key="source", mode="w")
        case "parquet":
            df_sources.drop("components", axis=1).to_parquet(out_path_host_cat)
            df_components.to_parquet(out_path_component_cat)
        case _:
            raise ValueError(f"Output file format '{fmt}' is not valid!")
