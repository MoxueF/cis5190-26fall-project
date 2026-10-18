# CIS 5190 Final Project

## Project Overview

## Development Setup

Prerequisites: Git and Python 3.12 with `venv` support.

### 1. Clone

```bash
git clone https://github.com/MoxueF/cis5190-26fall-project.git
cd cis5190-26fall-project
```

### 2. Create and activate the environment

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux (bash or zsh)**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Verify

```bash
python -c "import sys; print(sys.executable); assert sys.prefix != sys.base_prefix"
python -m pip check
python -c "import numpy, pandas, scipy, matplotlib, sklearn, ipykernel; print('All imports passed!')"
```

### 5. Select the project interpreter

Set the development environment's Python interpreter to:

- Windows: `.venv\Scripts\python.exe`
- macOS / Linux: `.venv/bin/python`

Configure Ruff integration to use the rules in `pyproject.toml`.

### Environment maintenance

- Reactivate `.venv` when opening a new terminal; reuse the existing environment.
- Record direct dependency changes in `requirements.txt`.
- Synchronize dependencies with `python -m pip install -r requirements.txt`.
- Check dependency compatibility with `python -m pip check`.
- Exit the environment with `deactivate`.
