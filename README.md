# punpy: Propagating Uncertainties with PYthon

[![Tests](https://github.com/comet-toolkit/punpy/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/comet-toolkit/punpy/actions/workflows/tests.yml)
[![Documentation Status](https://readthedocs.org/projects/punpy/badge/?version=latest)](https://punpy.readthedocs.io/en/latest/?badge=latest)
[![PyPI](https://img.shields.io/pypi/v/punpy)](https://pypi.org/project/punpy/)

**punpy** is a Python software package to propagate random, structured and systematic uncertainties through a given measurement function.

punpy is part of the [CoMet Toolkit](https://www.comet-toolkit.org) (community metrology toolkit), and can combined with the [obsarray](https://obsarray.readthedocs.io/en/latest/) (Measurement uncertainty handling in Python) for efficient definition, storing and interfacing with uncertainty information using standardised metadata.

## Installation

punpy is installable via pip:

```bash
pip install punpy
```

## Documentation

For more information visit our [documentation](https://punpy.readthedocs.io/en/latest).

## Development

Clone the repository and install it in editable mode with the development
extras:

```bash
pip install -e ".[dev]"   # Development tools (ruff, mypy, pytest, …)
pip install -e ".[docs]"  # Documentation build (sphinx, …)
```

Install the pre-commit hooks after cloning:

```bash
pre-commit install
```

When you commit, `ruff` will lint and format your code and `mypy` will
type-check it. If it makes corrections the commit will be aborted so you can
review the changes — just commit again once you are happy.

Run the test suite with:

```bash
pytest
```

### Releasing

The package version is derived from git tags by
[setuptools_scm](https://setuptools-scm.readthedocs.io), so there is no
version number to edit in the source. To release, tag the release commit and
push the tag:

```bash
git tag v<X.Y.Z>
git push origin v<X.Y.Z>
```

This triggers the `publish.yml` GitHub Actions workflow, which runs the tests,
builds the sdist and wheel, and publishes them to PyPI via trusted publishing.
The workflow can also be run manually from the GitHub Actions UI (type
`publish` in the confirmation input).

## Compatibility

punpy requires Python 3.11 or later and is tested on Python 3.11, 3.12, and
3.13.

## License

punpy is free software licensed under the
[GNU Lesser General Public License (v3)](./LICENSE).

## Acknowledgements

punpy has been developed by [Pieter De Vis](https://www.comet-toolkit.org/author/pieter-de-vis/).

The development has been funded by:

* The UK's Department for Business, Energy and Industrial Strategy's (BEIS) National Measurement System (NMS) programme
* The IDEAS-QA4EO project funded by the European Space Agency.

## Project status

punpy is under active development. It is beta software.
