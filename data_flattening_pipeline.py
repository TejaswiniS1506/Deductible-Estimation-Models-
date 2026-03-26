"""Data flattening pipeline for converting NDJSON to PyArrow format.

This script reads sampled NDJSON healthcare data and flattens it into
separate PyArrow tables for patient demographics and rx claims.

Configuration via environment variables:
    DATA_DIR: Base directory containing sampled data

Input:
    {DATA_DIR}/sampled_data/sample.ndjson

Output:
    {DATA_DIR}/patient.parquet: Patient demographics table
    {DATA_DIR}/rx.parquet: Flattened rx claims table

Example:
    python src/utils/data_flattening_pipeline.py
"""

import argparse
import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.data_flattening_lib import NEW_TO_ORIGINAL_COLUMN_MAP, DataFlattener

console = Console()


def create_parser() -> argparse.ArgumentParser:
    """Create argument parser for flattening pipeline."""
    parser = argparse.ArgumentParser(
        description="Flatten sampled NDJSON data to Parquet format",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        help="Data directory (overrides DATA_DIR env var)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["original", "new"],
        default="original",
        help="Which dataset to flatten (default: original)",
    )
    return parser


def print_summary_report(summary: dict) -> None:
    """Print formatted summary report.

    Args:
        summary: Dictionary containing summary statistics
    """
    table = Table(title="Flattening Summary", show_header=True, header_style="bold")
    table.add_column("Metric", style="cyan", no_wrap=True)
    table.add_column("Value", style="green")

    table.add_row("Total Patients", f"{summary['total_patients']:,}")
    table.add_row("Total RX Claims", f"{summary['total_rx_claims']:,}")
    table.add_row("Avg RX per Patient", f"{summary.get('avg_rx_per_patient', 0):.2f}")
    table.add_row("", "")
    table.add_row("Patient File", str(summary["patient_file"]))
    table.add_row("RX File", str(summary["rx_file"]))

    console.print("\n")
    console.print(table)


async def main() -> None:
    """Run data flattening pipeline."""
    # Load environment variables
    load_dotenv()

    parser = create_parser()
    args = parser.parse_args()

    data_dir = args.data_dir if args.data_dir else os.getenv("DATA_DIR")
    if not data_dir:
        console.print("[red]Error: DATA_DIR not set in .env file or --data-dir[/red]")
        sys.exit(1)

    # Set up paths based on dataset choice
    data_dir_path = Path(data_dir)
    if args.dataset == "new":
        input_file = data_dir_path / "sampled_data_new" / "sample.ndjson"
        output_dir = data_dir_path / "flattened_new"
    else:
        input_file = data_dir_path / "sampled_data" / "sample.ndjson"
        output_dir = data_dir_path / "flattened_original"

    # Validate input file exists
    if not input_file.exists():
        console.print(f"[red]Error: Input file not found: {input_file}[/red]")
        console.print(
            "[yellow]Tip: Run 'make generate-sample' first to create sample data[/yellow]"
        )
        sys.exit(1)

    # Print configuration
    console.print(
        Panel.fit(
            f"[bold]Data Flattening Pipeline[/bold]\n\n"
            f"Input file: {input_file}\n"
            f"Output directory: {output_dir}\n",
            title="Configuration",
            border_style="blue",
        )
    )

    # Run flattening
    console.print("\n[bold cyan]Starting data flattening...[/bold cyan]\n")

    # For new data, apply column mapping so models get expected column names
    column_map = NEW_TO_ORIGINAL_COLUMN_MAP if args.dataset == "new" else None
    include_mx = args.dataset == "new"

    flattener = DataFlattener(
        input_file=input_file,
        output_dir=output_dir,
        column_map=column_map,
        include_mx_claims=include_mx,
    )

    try:
        summary = flattener.flatten_data_parallel()
        print_summary_report(summary)

        console.print(
            Panel.fit(
                "[bold green]Flattening completed successfully![/bold green]",
                border_style="green",
            )
        )
    except Exception as e:
        console.print(f"[red]Error during flattening: {e}[/red]")
        raise


if __name__ == "__main__":
    asyncio.run(main())
