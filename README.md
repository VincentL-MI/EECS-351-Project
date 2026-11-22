# EECS-351-Project

## Setup

Requires Python 3.9 or newer.

### 1. Create the virtual environment (first time only)

```bash
python3 -m venv .venv
```

### 2. Activate it

macOS / Linux:

```bash
source .venv/bin/activate
```

Windows (PowerShell):

```powershell
.venv\Scripts\Activate.ps1
```

Your prompt should now start with `(.venv)`.

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## Running

With the environment activated:

```bash
# Run a Python script
python path/to/script.py

# Or launch Jupyter for notebooks
jupyter notebook
```

When you're done, run `deactivate` to leave the environment.

## Adding dependencies

Install the package, then add it to `requirements.txt` so everyone else gets it:

```bash
pip install <package>
echo "<package>" >> requirements.txt
```

Teammates pick up changes by re-running `pip install -r requirements.txt`.
