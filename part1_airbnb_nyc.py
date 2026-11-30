import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.cluster import KMeans
from sklearn.metrics import mean_absolute_error, r2_score
SEED=42
def fixture(n=3000):
    r=np.random.default_rng(SEED); hood=r.choice(['Brooklyn','Manhattan','Queens','Bronx','Staten Island'],n,p=[.28,.35,.2,.1,.07]); room=r.choice(['Entire home/apt','Private room','Shared room'],n,p=[.5,.42,.08]); reviews=r.poisson(35,n); days=r.integers(0,366,n)
    base=np.select([hood=='Manhattan',hood=='Brooklyn'],[210,150],default=105); price=np.maximum(35,base+55*(room=='Entire home/apt')+18*r.integers(0,5,n)+r.normal(0,45,n))
    df=pd.DataFrame({'neighbourhood_group':hood,'room_type':room,'latitude':r.normal(40.72,.06,n),'longitude':r.normal(-73.95,.08,n),'minimum_nights':r.integers(1,30,n),'number_of_reviews':reviews,'reviews_per_month':reviews/np.maximum(days/30,1),'calculated_host_listings_count':r.integers(1,15,n),'availability_365':days,'price':price})
    df.loc[r.random(n)<.06,'reviews_per_month']=np.nan; return df
def run(df=None):
    df=fixture() if df is None else df.copy(); print('rows/columns:',df.shape); df=df.drop_duplicates(); df=df[df.price.between(0,2000)]; df['log_price']=np.log1p(df.price)
    X=df.drop(columns=['price','log_price']); y=df.log_price; cat=X.select_dtypes('object').columns; num=X.columns.difference(cat)
    prep=ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num),('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore'))]),cat)])
    keep=IsolationForest(contamination=.02,random_state=SEED).fit_predict(df[num].fillna(df[num].median()))==1; df=df.loc[keep]; X=X.loc[keep]; y=y.loc[keep]
    df['cluster']=KMeans(n_clusters=4,n_init=10,random_state=SEED).fit_predict(prep.fit_transform(X)); xtr,xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=SEED)
    model=Pipeline([('prep',prep),('model',RandomForestRegressor(n_estimators=150,min_samples_leaf=2,random_state=SEED,n_jobs=-1))]); model.fit(xtr,ytr); pred=model.predict(xte)
    print({'MAE_log_price':round(mean_absolute_error(yte,pred),3),'R2_log_price':round(r2_score(yte,pred),3),'clusters':df.cluster.value_counts().to_dict(),'anomalies_removed':int((~keep).sum())}); return df,model
