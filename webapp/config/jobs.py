"""Generation queue settings (#731). Constants only; see services/job_queue.py."""

# How many map generations run at once; the rest wait in line, first come
# first served. Overridden by the GENERATION_MAX_CONCURRENT_JOBS environment
# variable, where 0 means no limit. The memory admission (#687) still applies
# on top: a job that has its turn can still wait for memory.
DEFAULT_MAX_CONCURRENT_JOBS = 1

# How often a queued job looks whether it is its turn, in seconds.
QUEUE_POLL_SECONDS = 0.25

# A queued job whose status nobody has asked for in this long, in seconds,
# leaves the queue: its browser tab was closed, and with one job at a time it
# would otherwise hold up everyone behind it. Generous on purpose: a browser
# throttles the timers of a tab in the background (Chrome to about once a
# minute after five minutes) and may freeze it altogether, so a user who
# switches tabs while waiting goes quiet without having left. Measured: a
# hidden tab stopped polling for over ten minutes (#731).
QUEUE_ABANDON_SECONDS = 15 * 60
