from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from open_skydive.agent.model import ModelError

if TYPE_CHECKING:
    import threading
    from collections.abc import Callable

    from open_skydive.agent.conversation import Conversation, Turn
    from open_skydive.agent.model import Model


class Compression:
    def __init__(
        self,
        conversation: Conversation,
        model: Model,
        lock: threading.Lock,
        closed: Callable[[], bool],
        notice: Callable[[str], None],
    ) -> None:
        self._conversation = conversation
        self._model = model
        self._lock = lock
        self._closed = closed
        self._notice = notice
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        prefix = self._conversation.pending_summary
        if prefix and self._task is None:
            self._task = asyncio.create_task(self._compress(prefix))

    async def cancel(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)

    async def _compress(self, prefix: tuple[Turn, ...]) -> None:
        try:
            history = [{"role": turn.role, "content": turn.text} for turn in prefix]
            summary = await self._model.summarize(history)
            with self._lock:
                if self._closed():
                    return
                self._conversation.compress(prefix, summary)
        except ModelError as error:
            self._notice(f"History compression failed: {error}")
        finally:
            self._task = None
