import pickle
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from autoprognosis import model
import argparse
import pandas as pd
import initpath_ap
import json
initpath_ap.init_sys_path()
import utilmlab
import logging
import os


def init_arg():
    parser = argparse.ArgumentParser()
    parser.add_argument("-i")
    parser.add_argument("-o")
    parser.add_argument("--startsample", type=int)
    parser.add_argument("--target")
    parser.add_argument("--model")
    parser.add_argument(
        "--separator",
        default=',',
        help="separator to use when writing to csv file")
    parser.add_argument(
        "--evaluate",
        help="evaluate and write results to a json file")
    return parser.parse_args()


if __name__ == '__main__':


    
    args = init_arg()
    fn = args.model
    fn_i = args.i
    fn_o = args.o
    lbl = args.target
    fn_eva = args.evaluate
    start_sample = args.startsample
    sep = args.separator
    
    if fn_o is not None:
        logger = utilmlab.init_logger(
            os.path.dirname(fn_o),
            'log_predict_ap.txt')
    else:
        logger = logging.getLogger()

    eva = model.evaluate()
    eva.set_metric('aucprc')

    assert os.path.isfile(fn) and os.path.isfile(fn_i)
    
    with open(fn, "rb") as fp:
        AP_mdl = pickle.load(fp)

    df = pd.read_csv(fn_i, sep=sep)

    if start_sample is not None:
        df = df[start_sample:]
    features = list(df.columns)
    if lbl in features:
        features.remove(lbl)
    X_ = df[features]
    Y_ = df[lbl] if lbl in df else None

    Y_hat0 = AP_mdl.predict_proba(X_)

    if fn_eva is not None:
        if Y_ is None:
            raise ValueError("Evaluation needs a target column")
        labels = pd.Index(AP_mdl.classes_).get_indexer(Y_)
        if (labels < 0).any() or len(set(labels)) != len(AP_mdl.classes_):
            raise ValueError("Evaluation requires all training classes and no unseen labels")
        eva_d = eva._scores(labels,Y_hat0)
        logger.info('evaluation:{}'.format(eva_d))
        with open(fn_eva, "w") as fp:
            json.dump(eva_d, fp)
        
    if fn_o is not None:
        logger.info('saving:{}'.format(fn_o))
        df = pd.DataFrame(
            Y_hat0,
            columns=['{}_{}'.format(lbl or 'probability', idx) for idx in AP_mdl.classes_])
        df.to_csv(fn_o, sep=sep, index=False)
