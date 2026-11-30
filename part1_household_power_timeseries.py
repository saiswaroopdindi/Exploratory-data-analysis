import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.metrics import mean_absolute_error
SEED=42
def fixture(days=730):
    idx=pd.date_range('2018-01-01',periods=days*24,freq='h'); t=np.arange(len(idx)); r=np.random.default_rng(SEED); y=1.2+.35*np.sin(2*np.pi*t/24)+.2*np.sin(2*np.pi*t/(24*7))+.08*r.normal(size=len(idx)); y[r.random(len(y))<.01]=np.nan; return pd.DataFrame({'global_active_power':y},index=idx)
def run(df=None):
    df=fixture() if df is None else df.copy(); df=df.asfreq('h'); df['global_active_power']=df.global_active_power.interpolate(limit=6).ffill().bfill(); df['hour']=df.index.hour; df['dow']=df.index.dayofweek; df['lag_1']=df.global_active_power.shift(1); df['lag_24']=df.global_active_power.shift(24); df['roll_24']=df.global_active_power.shift(1).rolling(24).mean(); df=df.dropna(); df['anomaly']=IsolationForest(contamination=.01,random_state=SEED).fit_predict(df[['global_active_power','lag_1','lag_24','roll_24']]); clean=df[df.anomaly==1]; features=['hour','dow','lag_1','lag_24','roll_24']; split=int(len(clean)*.8); m=RandomForestRegressor(n_estimators=120,random_state=SEED,n_jobs=-1).fit(clean[features].iloc[:split],clean.global_active_power.iloc[:split]); pred=m.predict(clean[features].iloc[split:]); print({'MAE':round(mean_absolute_error(clean.global_active_power.iloc[split:],pred),3),'rows':len(clean),'anomalies_removed':int((df.anomaly==-1).sum())}); return clean,m
