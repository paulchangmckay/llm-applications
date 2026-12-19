"""Session memory: the last few exchanges, held in RAM until you quit."""

MAX_EXCHANGES = 4


class Session:
    def __init__(self, max_exchanges: int = MAX_EXCHANGES):
        self.max_exchanges = max_exchanges
        self.exchanges: list[tuple[str, str]] = []

    def add(self, question: str, answer_summary: str) -> None:
        """Remember one exchange. Only the oldest ones fall out of the window."""
        self.exchanges.append((question, answer_summary))
        self.exchanges = self.exchanges[-self.max_exchanges:]

    def format(self) -> str:
        """The history as text for a prompt. Empty string if nothing yet."""
        return "\n".join(f"User: {q}\nAssistant: {a}" for q, a in self.exchanges)

    def __bool__(self) -> bool:
        return bool(self.exchanges)
