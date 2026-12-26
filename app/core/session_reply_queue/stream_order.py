import json

from app.core.constants import NOTIFICATION_STREAM_QUEUE_BYTES


class StreamEventOrder:
    def __init__(self, after_sequence_no: int = 0) -> None:
        self.cursor = after_sequence_no
        self.pending: dict[int, dict[str, object]] = {}
        self.active_execution_id: str | None = None
        self.active_start_sequence_no: int | None = None
        self.closed_execution_ids: set[str] = set()
        self.seen_event_ids: set[str] = set()
        self.needs_recovery: bool = False

    @staticmethod
    def _sequence_no(event: dict[str, object]) -> int | None:
        sequence_no = event.get("event_sequence_no")
        if not isinstance(sequence_no, int) or isinstance(sequence_no, bool) or sequence_no <= 0:
            return None
        return sequence_no

    def _discard_unpersisted_pending(self, execution_id: str) -> None:
        retained: dict[int, dict[str, object]] = {}
        for sequence_no, event in self.pending.items():
            if event.get("execution_id") == execution_id and event.get("persisted") is not True:
                continue
            retained[sequence_no] = event
        self.pending = retained

    def _retain_persisted_pending(self) -> None:
        retained: dict[int, dict[str, object]] = {}
        for sequence_no, event in self.pending.items():
            if event.get("persisted") is True:
                retained[sequence_no] = event
        self.pending = retained

    def _pending_json_bytes(self) -> int:
        encoded = json.dumps(
            self.pending,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
        return len(encoded)

    def _accept_unsequenced(self, event: dict[str, object]) -> bool:
        event_id = event.get("event_id")
        if not isinstance(event_id, str):
            return True
        if event_id in self.seen_event_ids:
            return False
        self.seen_event_ids.add(event_id)
        return True

    def _start_execution(self, execution_id: str, sequence_no: int | None) -> None:
        previous_execution_id = self.active_execution_id
        if previous_execution_id is not None:
            self.closed_execution_ids.add(previous_execution_id)
        self.active_execution_id = execution_id
        if previous_execution_id is not None:
            self._discard_unpersisted_pending(previous_execution_id)
        self.active_start_sequence_no = sequence_no
        if sequence_no is not None and sequence_no <= self.cursor:
            self.cursor = sequence_no - 1

    def _accept_execution(
        self,
        event: dict[str, object],
        sequence_no: int | None,
        from_database: bool,
    ) -> bool:
        execution_id = event.get("execution_id")
        if not isinstance(execution_id, str):
            return True
        is_stream_start = event.get("type") == "stream_start"
        if is_stream_start and execution_id in self.closed_execution_ids:
            return False
        if is_stream_start and execution_id != self.active_execution_id and sequence_no is not None and self.active_start_sequence_no is not None and sequence_no <= self.active_start_sequence_no:
            self.closed_execution_ids.add(execution_id)
            return False
        if is_stream_start and execution_id != self.active_execution_id:
            self._start_execution(execution_id, sequence_no)
            return True
        if not is_stream_start and not from_database and execution_id in self.closed_execution_ids:
            return False
        return True

    def _discard_pending_through(self, sequence_no: int) -> None:
        retained: dict[int, dict[str, object]] = {}
        for pending_sequence_no, event in self.pending.items():
            if pending_sequence_no > sequence_no:
                retained[pending_sequence_no] = event
        self.pending = retained

    def add(
        self,
        event: dict[str, object],
        *,
        from_database: bool = False,
    ) -> list[dict[str, object]]:
        deliverable_event = event
        if from_database:
            deliverable_event = {**event, "persisted": True}

        sequence_no = self._sequence_no(event)
        if not self._accept_execution(event, sequence_no, from_database):
            return []
        if sequence_no is None and not self._accept_unsequenced(event):
            return []
        if sequence_no is None:
            return [deliverable_event]
        if sequence_no <= self.cursor:
            return []
        if sequence_no > self.cursor + 1:
            self.needs_recovery = True
        if from_database and sequence_no > self.cursor + 1:
            self.cursor = sequence_no - 1
            self._discard_pending_through(self.cursor)

        self.pending[sequence_no] = deliverable_event
        overflowed = self._pending_json_bytes() > NOTIFICATION_STREAM_QUEUE_BYTES
        if overflowed:
            self._retain_persisted_pending()

        deliverable = []
        while self.cursor + 1 in self.pending:
            self.cursor += 1
            deliverable.append(self.pending.pop(self.cursor))
        has_pending_gap = bool(self.pending) and self.cursor + 1 not in self.pending
        self.needs_recovery = overflowed or has_pending_gap
        return deliverable
