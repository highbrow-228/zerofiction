# Local imports
from common.progress import Progress, duration


def test_duration_reads_well() -> None:
    assert duration(9) == "9s"
    assert duration(250) == "4m 10s"
    assert duration(3725) == "1h 02m"


def test_step_counts_and_estimates() -> None:
    progress = Progress(4)
    progress.start -= 10
    assert progress.step().startswith("[1/4 25%, 10s gone, ~30s left]")
