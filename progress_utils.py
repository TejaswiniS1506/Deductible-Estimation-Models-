"""Utilities for Rich progress bars."""

from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)


def create_progress_bar(console: Console) -> Progress:
    """Create a standardized Rich Progress bar with common columns.

    Args:
        console: Rich Console instance to use

    Returns:
        Configured Progress instance

    Example:
        >>> from rich.console import Console
        >>> console = Console()
        >>> with create_progress_bar(console) as progress:
        ...     task = progress.add_task("Processing...", total=100)
        ...     # work here
    """
    return Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(bar_width=40),
        TaskProgressColumn(),
        MofNCompleteColumn(),
        TextColumn("•"),
        TimeElapsedColumn(),
        TextColumn("•"),
        TimeRemainingColumn(),
        console=console,
        transient=False,
    )


def create_progress_bar_with_info(console: Console) -> Progress:
    """Create a Progress bar with an additional info field for sampling.

    Args:
        console: Rich Console instance to use

    Returns:
        Configured Progress instance with sampled_info field

    Example:
        >>> with create_progress_bar_with_info(console) as progress:
        ...     task = progress.add_task("Sampling...", total=100, sampled_info="0 sampled")
        ...     progress.update(task, sampled_info="10 sampled")
    """
    return Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(bar_width=40),
        TaskProgressColumn(),
        MofNCompleteColumn(),
        TextColumn("•"),
        TextColumn("[cyan]{task.fields[sampled_info]}"),
        TextColumn("•"),
        TimeElapsedColumn(),
        TextColumn("•"),
        TimeRemainingColumn(),
        console=console,
        transient=False,
    )
