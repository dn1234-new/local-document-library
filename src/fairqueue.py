"""A fair queue for questions (multi-user phase 2a).

The chat server answers up to `slots` questions at once (RAG_CONCURRENT; in multi-user mode the
default is Ollama's parallel slots, src/workers.model_slots()). More questions wait here. When a
slot frees, it goes to the user who has waited longest for a turn, not to whoever sent the most
questions: users take turns (round robin), so one person sending ten questions delays everyone
else by at most one question each round. A user may have at most `per_user` questions waiting.

Runs on the server's event loop (asyncio, one thread), so it needs no locks.
"""
import asyncio
from collections import OrderedDict, deque


class QueueFull(Exception):
    pass


class FairQueue:
    def __init__(self, slots: int, per_user: int = 3):
        self.slots = max(1, slots)
        self.per_user = per_user
        self.busy = 0
        self._waiting: "OrderedDict[str, deque]" = OrderedDict()   # user -> their waiting futures, in turn order

    def waiting(self) -> int:
        return sum(len(d) for d in self._waiting.values())

    def must_wait(self) -> bool:
        return self.busy >= self.slots or self.waiting() > 0

    async def acquire(self, user: str) -> None:
        if not self.must_wait():
            self.busy += 1
            return
        mine = self._waiting.get(user)
        if mine is not None and len(mine) >= self.per_user:
            raise QueueFull(f"you already have {len(mine)} questions waiting")
        fut = asyncio.get_running_loop().create_future()
        self._waiting.setdefault(user, deque()).append(fut)
        try:
            await fut
        except asyncio.CancelledError:   # the client went away while waiting
            if fut.done() and not fut.cancelled():
                self.release()           # it was handed a slot just before: pass it on
            else:
                q = self._waiting.get(user)
                if q and fut in q:
                    q.remove(fut)
                    if not q:
                        del self._waiting[user]
            raise

    def release(self) -> None:
        """Hand the slot to the next user in turn, or free it."""
        while self._waiting:
            user, q = next(iter(self._waiting.items()))
            fut = q.popleft()
            del self._waiting[user]
            if q:
                self._waiting[user] = q   # back of the line for their next question
            if not fut.done():
                fut.set_result(None)
                return
        self.busy -= 1
