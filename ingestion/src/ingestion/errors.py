class InvalidUpload(ValueError):
    """The uploaded file cannot be indexed, the message says why."""


class ReportsFailed(RuntimeError):
    """Some reports of a corpus step failed, the message names them."""
