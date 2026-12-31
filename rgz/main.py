"""Processes Radio Galaxy Zoo raw data."""

import logging
from pathlib import Path

import click

import rgz.catalogue
import rgz.classifications
import rgz.consensus
import rgz.subjects

logger = logging.getLogger(__name__)


@click.group()
@click.option(
    "--verbose",
    is_flag=True,
)
def cli(verbose: bool = False):
    if verbose:
        logging.basicConfig(level=logging.INFO)


@cli.command()
@click.option(
    "--in",
    "in_",
    type=click.Path(resolve_path=True, path_type=Path),
    help="Contains one JSON subject per line, exported from RGZ.",
)
@click.option(
    "--out",
    type=click.Path(resolve_path=True, path_type=Path),
    help="JSON file to write reduced subjects to.",
)
@click.option(
    "--cache",
    type=click.Path(
        resolve_path=True, dir_okay=True, file_okay=False, exists=True, path_type=Path
    ),
    help="Where to download files to.",
)
def subjects(in_: Path, out: Path, cache: Path):
    """Processes RGZ subjects."""
    rgz.subjects.process(in_, cache, out)


@cli.command()
@click.option(
    "--in",
    "in_",
    type=click.Path(resolve_path=True, path_type=Path),
    help="Contains one JSON classification per line, exported from RGZ.",
)
@click.option(
    "--subjects",
    type=click.Path(resolve_path=True, path_type=Path),
    help="Reduced RGZ subjects JSON.",
)
@click.option(
    "--out",
    type=click.Path(resolve_path=True, path_type=Path),
    help="JSON file to write reduced classifications to.",
)
def classifications(in_: Path, subjects: Path, out: Path):
    """Processes RGZ classifications."""
    rgz.classifications.process(in_, subjects, out)


@cli.command()
@click.option(
    "--classifications",
    type=click.Path(resolve_path=True, path_type=Path),
    help="JSON file with the reduced RGZ classifications.",
)
@click.option(
    "--out",
    type=click.Path(resolve_path=True, path_type=Path),
    help=(
        "JSON file to output the reduced RGZ classifications "
        "alongside the AllWISE catalogue cross-identifications."
    ),
)
def host_lookup(classifications: Path, out: Path):
    """Looks up missing host galaxy locations."""
    rgz.classifications.host_lookup(classifications, out)


@cli.command()
@click.option(
    "--subjects",
    type=click.Path(resolve_path=True, path_type=Path),
    help="JSON file with the reduced RGZ subjects.",
)
@click.option(
    "--classifications",
    type=click.Path(resolve_path=True, path_type=Path),
    help="JSON file with the reduced, cross-matched RGZ classifications.",
)
@click.option(
    "--out",
    type=click.Path(resolve_path=True, path_type=Path),
    help=("JSON file to output the aggregated RGZ classifications."),
)
@click.option(
    "--method",
    type=click.Choice(rgz.consensus.AggregationMethod, case_sensitive=False),
    default=rgz.consensus.AggregationMethod.DR1,
    help="Aggregation method to use.",
)
@click.option(
    "--max-subset-size",
    type=int,
    default=rgz.consensus._MAX_SUBSET_SIZE,
    show_default=True,
    help="Maximum number of radio islands allowed in a partition subset.",
)
def aggregate(
    subjects: Path,
    classifications: Path,
    out: Path,
    method: rgz.consensus.AggregationMethod,
    max_subset_size: int,
):
    """Aggregates classifications into a consensus for each subject."""
    rgz.consensus.aggregate(
        subjects, classifications, out, method, max_subset_size=max_subset_size
    )


@cli.command()
@click.option(
    "--consensus",
    type=click.Path(resolve_path=True, path_type=Path),
    help="JSON file with the aggregated RGZ classifications.",
)
@click.option(
    "--out",
    type=click.Path(resolve_path=True, path_type=Path),
    help=("TODO: write help"),
)
@click.option(
    "--format",
    type=click.Choice(rgz.catalogue.VALID_OUTPUT_FORMATS),
)
def catalogue(
    consensus: Path,
    out: Path,
    format: str,
):
    """Exports host and component catalogues from aggregated subjects."""
    rgz.catalogue.generate_catalogues(consensus, out_path_prefix=out, fmt=format)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    cli()
