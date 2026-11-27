"""Compare predicted error probability to observed mistakes in training-defined bands."""
import numpy as np
import pandas as pd
from clean import HERE

def run():
    rows=[]
    for path in sorted(HERE.glob('*/warnings.csv')):
        training=pd.read_csv(path.parent/'train_oof.csv')
        trials=pd.read_csv(path)
        train_risk=np.minimum(training.p1,1-training.p1)
        risk=np.minimum(trials.p1,1-trials.p1)
        bands=np.quantile(train_risk,[.25,.5,.75])
        for i in range(4):
            selected=np.searchsorted(bands,risk,side='right')==i
            y=trials.error[selected].astype(int)
            rows.append(dict(session=path.parent.name,band=i+1,trials=len(y),errors=int(y.sum()),mean_predicted_error=risk[selected].mean(),observed_error=y.mean(),mean_squared_probability_error=((risk[selected]-y)**2).mean()))
    pd.DataFrame(rows).to_csv(HERE/'warning_calibration.csv',index=False)
if __name__=='__main__':run()
