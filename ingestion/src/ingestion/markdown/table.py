from __future__ import annotations


class MarkdownTable:
    """A Markdown table that may go on over the next pages."""

    def __init__(self, text: str) -> None:
        header, self.separator, *rows = text.split("\n")
        # The header first, then the other rows
        self.rows = [header, *rows]

    @staticmethod
    def is_table(text: str) -> bool:
        return text.startswith("|")

    @property
    def columns(self) -> int:
        return self.separator.count("|") - 1

    def append(self, part: MarkdownTable) -> None:
        """Adds the rows of the table's part from the next page."""
        # Many reports repeat the header rows on every page
        # others go on with plain rows
        repeated = 0

        for mine, theirs in zip(self.rows, part.rows, strict=False):
            if mine != theirs:
                break

            repeated += 1

        self.rows += part.rows[repeated:]

    def __str__(self) -> str:
        header, *rows = self.rows
        return "\n".join([header, self.separator, *rows])
