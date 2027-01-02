# hearth 0.5.4

Install: see https://hanlexon.github.io/hearth/ — or `hearth update` (`hearth update --rollback` goes back).

- **The install command counts the download by country**, for the map on https://hanlexon.github.io/. It sends "one more hearth" and says so; only the country and a number are kept, never the address. `DO_NOT_TRACK=1` or `HEARTH_NO_COUNT=1` turns it off, and automated runs (CI) are not counted. The install does not depend on it. hearth itself, `hearth update` included, reports nothing.

Nothing else changed since [0.5.3](release-notes-0.5.3.md).
