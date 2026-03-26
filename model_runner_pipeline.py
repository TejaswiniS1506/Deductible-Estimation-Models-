"""Model runner pipeline for executing deductible estimation models.

This script loads flattened patient, rx, and medical claims data, runs registered
models asynchronously, and saves results to CSV files.

Configuration via environment variables:
    DATA_DIR: Base directory containing flattened parquet files

Input:
    {DATA_DIR}/patient.parquet: Patient demographics
    {DATA_DIR}/rx.parquet: Flattened rx claims
    {DATA_DIR}/mx.parquet: Flattened medical claims

Output:
    {DATA_DIR}/model_results/{model_name}_results.csv: Results for each model

Example:
    python src/utils/model_runner_pipeline.py
"""

import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))


import utils.models as models_module
from utils.model_runner_lib import ModelRunner

console = Console()


def create_parser() -> argparse.ArgumentParser:
    """Create argument parser for model runner pipeline."""
    parser = argparse.ArgumentParser(
        description="Run deductible estimation models on flattened data",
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
        help="Which dataset to run models on (default: original)",
    )
    parser.add_argument(
        "--payer-channel",
        type=str,
        default="Commercial",
        help="Filter claims to this primary_payer__channel value (default: Commercial). "
        "Pass 'none' to include all claims.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable verbose debug logging.",
    )
    return parser


def discover_and_register_models(runner: ModelRunner) -> None:
    """Automatically discover and register all models from utils.models.

    Args:
        runner: ModelRunner instance to register models with
    """
    console.print("\n[bold cyan]Discovering models...[/bold cyan]")

    # Get all exported model functions from utils.models
    model_functions = []
    for name in models_module.__all__:
        func = getattr(models_module, name)
        if callable(func):
            model_functions.append((name, func))

    console.print(f"Found {len(model_functions)} model(s)")

    for func_name, func in model_functions:
        model_id = func_name.replace("_model", "").replace("_", "-")
        runner.register_model(model_id, func)
        console.print(f"Registered: {model_id}")


async def main() -> None:
    """Run model execution pipeline."""
    load_dotenv()

    parser = create_parser()
    args = parser.parse_args()

    data_dir = args.data_dir if args.data_dir else os.getenv("DATA_DIR")
    if not data_dir:
        console.print("[red]Error: DATA_DIR not set in .env file or --data-dir[/red]")
        sys.exit(1)

    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
        console.print("[yellow]Debug logging enabled[/yellow]")

    data_dir_path = Path(data_dir)

    patient_file = data_dir_path / "patient.parquet"
    rx_file = data_dir_path / "rx.parquet"
    mx_file = data_dir_path / "mx.parquet"

    output_dir = data_dir_path / "model_results"

    # Validate input files exist
    for label, path in [
        ("Patient", patient_file),
        ("RX", rx_file),
        ("Medical", mx_file),
    ]:
        if not path.exists():
            console.print(f"[red]Error: {label} file not found: {path}[/red]")
            console.print(
                "[yellow]Tip: Run 'make flatten-sample' first to create parquet files[/yellow]"
            )
            sys.exit(1)

    console.print(
        Panel.fit(
            f"[bold]Deductible Model Runner[/bold]\n\n"
            f"Patient file: {patient_file}\n"
            f"RX file: {rx_file}\n"
            f"MX file: {mx_file}\n"
            f"Output directory: {output_dir}\n",
            title="Configuration",
            border_style="blue",
        )
    )

    # Convert "none" string to None so argparse default stays a string
    payer_channel = None if args.payer_channel.lower() == "none" else args.payer_channel

    runner = ModelRunner(
        patient_file=patient_file,
        rx_file=rx_file,
        mx_file=mx_file,
        output_dir=output_dir,
        max_concurrent_persons=64,
        max_concurrent_models=5,
        payer_channel_filter=payer_channel,
    )

    discover_and_register_models(runner)

    console.print("\n[bold cyan]Running models (multiprocessing)...[/bold cyan]\n")

    try:
        results = runner.run_all_models_parallel()

        console.print()
        runner.save_results_sync(results)
        runner.print_summary()

        console.print(
            Panel.fit(
                "[bold green]Model execution completed successfully![/bold green]",
                border_style="green",
            )
        )

    except Exception as e:
        console.print(f"[red]Error during model execution: {e}[/red]")
        raise


if __name__ == "__main__":
    asyncio.run(main())
