"""Random sampling strategy."""

import random
from typing import Any

from utils.sampling_strategies.base import SamplingStrategy


class RandomSamplingStrategy(SamplingStrategy):
    """Random sampling based on sample rate.

    This is the traditional random sampling approach where each person_id
    has a fixed probability (sample_rate) of being included in the sample.

    The decision is made once per person_id and cached for consistency.

    Attributes:
        sample_rate: Float between 0 and 1 representing sampling probability
        random_seed: Integer seed for reproducible random sampling
        person_sample_map: Cache of sampling decisions per person_id
        total_person_ids: Count of unique person_ids seen
        sampled_person_ids: Count of person_ids sampled
    """

    def __init__(self, sample_rate: float, random_seed: int = 42) -> None:
        """Initialize random sampling strategy.

        Args:
            sample_rate: Float between 0 and 1 (e.g., 0.1 = 10% sample)
            random_seed: Integer seed for reproducibility (default: 42)

        Raises:
            ValueError: If sample_rate is not between 0 and 1
        """
        if not 0 < sample_rate <= 1:
            raise ValueError(f"sample_rate must be between 0 and 1, got {sample_rate}")

        self.sample_rate = sample_rate
        self.random_seed = random_seed
        self.person_sample_map: dict[str, bool] = {}
        self.total_person_ids: int = 0
        self.sampled_person_ids: int = 0

        # Initialize random generator
        random.seed(self.random_seed)

    @property
    def needs_full_record(self) -> bool:
        """Random sampling only needs person_id, not full record."""
        return False

    def should_sample(self, person_id: str, person_record: dict[str, Any]) -> bool:
        """Determine if person should be sampled using random draw.

        Args:
            person_id: Unique person identifier
            person_record: Full person record (unused for random sampling)

        Returns:
            True if person should be sampled, False otherwise
        """
        # Check cache first
        if person_id in self.person_sample_map:
            return self.person_sample_map[person_id]

        # Make new sampling decision
        self.total_person_ids += 1
        random_draw = random.random()  # noqa: S311
        include = random_draw < self.sample_rate

        # Cache the decision
        self.person_sample_map[person_id] = include

        if include:
            self.sampled_person_ids += 1

        return include

    def finalize(self) -> dict[str, Any]:
        """Return statistics about random sampling.

        Returns:
            Dictionary with total_person_ids, sampled_person_ids, and actual rate
        """
        actual_rate = (
            self.sampled_person_ids / self.total_person_ids
            if self.total_person_ids > 0
            else 0.0
        )

        return {
            "strategy": "random",
            "sample_rate": self.sample_rate,
            "random_seed": self.random_seed,
            "total_person_ids": self.total_person_ids,
            "sampled_person_ids": self.sampled_person_ids,
            "actual_sample_rate": actual_rate,
        }
