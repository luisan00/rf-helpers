# SPDX-FileCopyrightText: 2026 Luis A. Ruiz <luisan00@hotmail.com>
# SPDX-License-Identifier: LGPL-2.1-only
"""Progress reports and cancellation of long operations.

Long operations take an optional callback, called as progress(done, total), where done and
total count the units of work (samples for most of them). A graphical interface can use it
to move a progress bar and to stop the operation: if the callback returns False, the
operation stops by raising Cancelled. The callback runs in the thread of the operation.
"""

from __future__ import annotations

from typing import Callable, Optional

Progress = Callable[[int, int], Optional[bool]]


class Cancelled(Exception):
    """The progress callback asked to stop."""


def report(progress: Progress | None, done: int, total: int) -> None:
    """Call the progress callback, if any, and stop if it says so."""
    if progress is not None and progress(int(done), int(total)) is False:
        raise Cancelled()
