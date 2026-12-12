# EECS-351-Project

## Overivew

```
augment_data.py         #Data augmentation 
cnn.py                  #CNN Training and Confusion matrix output 
models.py               #Wrapper for sklearn modules 
traditional_models.py.  #KNN (and others) Training and Confusion matrix output
```

## Setup

```
#Step 1
python3 -m venv .venv

#Step 2

#macOC / Linux
source .venv/bin/activate 

#Windows
.venv\Scripts\Activate.ps1 

pip install --upgrade pip
pip install -r requirements.txt

python tooling/[file-to-run].py
```