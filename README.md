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

## Outline of Steps:
1) Decide on which regular models we should use <- The simple ones we went over in class seem like good options 
    * K-Nearest Neighbor
    * Support Vector Machines
    * Decision Trees
    * Naïve Bayes

2) Preprocess Data

3) Build the Chosen models

4) Build CNN Deep learning model  

5) Compare the output of all models, how well do they classify data


## Misc:
- To compare how much data each exercise has in the public dataset vs what we recorded (and
  what's already in `train/` / `test/`), open the **Exercise coverage** tab of the Data
  Handler, or print the same table in the terminal:
```
python aux_tooling/data_handler.py --coverage
```
- If you want to view how many of each exercise we have run the following command in the terminal (naming convention does have to be satisfied
```
ls *.csv | cut -d_ -f2 | sort | uniq -c | sort -rn
```
