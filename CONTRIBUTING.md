# Contributing to hearth

**The most useful thing: tell us how it runs on your computer.** hearth is run by us on NVIDIA under
Linux. AMD cards, Apple Silicon and Windows are experimental until somebody has reported on them.
[Open an issue](https://github.com/hanlexon/hearth/issues/new) with your system, graphics card, memory,
the model you installed, its measured speed from the setup page, and what went wrong, if anything.

**Found a bug?** Add the hearth version and the lines around it from `hearth logs`. Read them first:
take out anything private.

**Have a question or an idea?** Start a [discussion](https://github.com/hanlexon/hearth/discussions).

**Want to write code?** Open an issue first, or pick one labelled
[good first issue](https://github.com/hanlexon/hearth/labels/good%20first%20issue).

1. `make build`, then `make test`: see [Develop](README.md#develop).
2. Add a test for what you changed.
3. Open a pull request that does one thing, and say what you ran it on.

Contributions are accepted under the project's licence, [Apache-2.0](LICENSE).
