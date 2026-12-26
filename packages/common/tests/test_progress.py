# Local imports
from common.progress import Progress, duration


def test_duration_reads_well() -> None:
    assert duration(9) == "9s"
    assert duration(60) == "1m 00s"
    assert duration(250) == "4m 10s"
    assert duration(3725) == "1h 02m"


def test_step_counts_and_estimates() -> None:
    progress = Progress(4)
    progress.start -= 10
    assert progress.step().startswith("[1/4 25%, 10s gone, ~30s left]")


def test_estimate_uses_the_time_of_one_item() -> None:
    progress = Progress(4)
    progress.start -= 10
    progress.step()
    # Two items took 10 seconds, so the other two take 10 more
    assert progress.step() == "[2/4 50%, 10s gone, ~10s left]"
