"""Minimal Windows stand-in for the parts of `fcntl` the toolkit uses.

The scoring toolkit (toolkit/score_exams.py, toolkit/compile_ai_grades.py) only
calls `fcntl.flock(fd, LOCK_EX | LOCK_NB)` and `fcntl.flock(fd, LOCK_UN)` on
small lock files. This maps those calls onto `msvcrt.locking`, raising
BlockingIOError when the lock is held, exactly as the toolkit expects.

Only on sys.path on Windows (scripts/setup_env.py writes a .pth into the venv).
Never imported on macOS/Linux, where the real fcntl module exists.
"""
import msvcrt
import os

LOCK_SH = 1
LOCK_EX = 2
LOCK_NB = 4
LOCK_UN = 8


def flock(fd, operation):
    # Lock the first byte of the file; position must be at 0 for lock and unlock.
    os.lseek(fd, 0, os.SEEK_SET)
    if operation & LOCK_UN:
        try:
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        return
    mode = msvcrt.LK_NBLCK if operation & LOCK_NB else msvcrt.LK_LOCK
    try:
        msvcrt.locking(fd, mode, 1)
    except OSError as exc:
        raise BlockingIOError(str(exc)) from exc
