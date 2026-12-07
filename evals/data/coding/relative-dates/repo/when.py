
from datetime import datetime

def ago(then: datetime, now: datetime) -> str:
    """How long ago `then` was: "just now" under a minute; "1 minute ago",
    "N minutes ago" under an hour; "1 hour ago", "N hours ago" under a day;
    "yesterday" for 1 day; "N days ago" under 30 days; else the date as
    YYYY-MM-DD. Whole units, rounded down."""
    raise NotImplementedError
