# Standard library imports
import time


class Progress:
    """Tells how far a loop over items is and how long it has left."""

    def __init__(self, total: int) -> None:
        self.total = total
        self.done = 0
        self.start = time.perf_counter()

    def step(self) -> str:
        """Counts one more item done and describes where the loop is."""
        self.done += 1
        elapsed = time.perf_counter() - self.start

        # Assumes the items left take as long as the ones done
        left = elapsed / self.done * (self.total - self.done)
        percent = self.done * 100 // self.total
        return (
            f"[{self.done}/{self.total} {percent}%,"
            f" {duration(elapsed)} gone, ~{duration(left)} left]"
        )

    def elapsed(self) -> str:
        return duration(time.perf_counter() - self.start)


def duration(seconds: float) -> str:
    """Writes 3725 seconds as 1h 02m, 250 as 4m 10s and 9 as 9s."""
    minutes, seconds = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)

    if hours:
        return f"{hours}h {minutes:02d}m"

    if minutes:
        return f"{minutes}m {seconds:02d}s"

    return f"{seconds}s"
