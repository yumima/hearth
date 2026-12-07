
from datetime import datetime

def ago(then: datetime, now: datetime) -> str:
    s = int((now - then).total_seconds())
    if s < 60:
        return "just now"
    if s < 3600:
        m = s // 60
        return "1 minute ago" if m == 1 else f"{m} minutes ago"
    if s < 86400:
        h = s // 3600
        return "1 hour ago" if h == 1 else f"{h} hours ago"
    d = s // 86400
    if d == 1:
        return "yesterday"
    if d < 30:
        return f"{d} days ago"
    return then.strftime("%Y-%m-%d")
