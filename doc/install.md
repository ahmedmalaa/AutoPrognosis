# Installation and command line interface

Please run these commands in the repository root. (We ran the examples in this repo under Python 3.12.) 

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -U pip
python -m pip install -e '.[full,test]'
python -m pytest -q
```

## Handling CSV file

Please use the column name in the input header for `--target`. We treat every other column as a feature. We do not check for things like label leakage automatically so make sure you remove patient IDs, future measurements, etc.

```sh
python alg/autoprognosis/autoprognosis.py -i train.csv --target outcome \
  -o run --prior benchmark --cv 3 --it 3 --seed 18 --model run/model.pkl
python alg/autoprognosis/autoprognosis_report.py -i run
python alg/autoprognosis/autoprognosis_predict.py -i test.csv --target outcome \
  --model run/model.pkl -o run/probabilities.csv --evaluate run/evaluation.json
```
