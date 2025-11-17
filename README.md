# pySpat

**pySpat** is a Python package for spatial point pattern analysis.

The goal of pySpat is to provide a fully native, extensible spatial statistics library in Python, beginning with the core structures and validations needed for spatial data handling.

## Current Status: Core Framework 

#### Core Classes
- `Window`: Represents axis-aligned rectangular observation windows.
  - Validates bounds
  - Computes area, width, height
  - Checks whether given points lie inside

- `PointPattern`: Represents 2D spatial point patterns.
  - Stores point coordinates and optional marks
  - Validates points within a window
  - Provides summary and coordinate access methods

#### Testing
- Full `pytest` test suite for:
  - `Window`
  - `PointPattern`


## Design Philosophy
- Minimal dependencies (`numpy`, `scipy`)
- Transparent, scientific structure
- Designed with clarity and extensibility in mind

## Installation & Usage
Not always updating on PyPi, so build directly from repo.
```bash
# Clone the repository
$ git clone https://github.com/j-peyton/pySpat
$ pip install {your_path}/pySpat
```

## Author
Jack Peyton,
November 2025

## License
MIT
