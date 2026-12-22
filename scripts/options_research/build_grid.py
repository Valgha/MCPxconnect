"""Per expiry: minutes x strikes x (CE,PE) close grid, last 12 sessions, strikes within 7% of spot. Reports duplicate conflicts."""
import sys,glob,os,numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
def one(a):
    f,out=a; x=pd.read_parquet(f,columns=['timestamp','close','volume','strike','option_type']); e=os.path.basename(f)[:10]
    x['t']=x.timestamp.dt.tz_convert('Asia/Kolkata').dt.tz_localize(None); x=x[(x.t.dt.hour*60+x.t.dt.minute).between(555,929)]
    d=np.sort(x.t.dt.normalize().unique())[-12:]; x=x[x.t>=d[0]]
    g=x[x.duplicated(['t','strike','option_type'],keep=False)].groupby(['t','strike','option_type']).close.agg(['min','max'])
    rel=(g['max']/g['min']-1); conf=(rel>.02).sum(),len(g)
    x=x.sort_values('volume').drop_duplicates(['t','strike','option_type'],keep='last')
    days=pd.DatetimeIndex(d); T=pd.DatetimeIndex(np.concatenate([pd.date_range(q+pd.Timedelta(minutes=555),periods=375,freq='min') for q in days])); K=np.sort(x.strike.unique())
    G=np.full((len(T),len(K),2),np.nan,np.float32); ti=T.get_indexer(x.t); ki=np.searchsorted(K,x.strike); ci=(x.option_type.str[0]=='P').astype(int).values; G[ti,ki,ci]=x.close.values
    np.savez_compressed(f'{out}/{e}.npz',T=T.values.astype('datetime64[m]').astype(np.int64),K=K,G=G); return e,conf[0],conf[1],len(x)
if __name__=='__main__':
    D,out=sys.argv[1:3]; os.makedirs(out,exist_ok=True)
    with ProcessPoolExecutor(5) as p: r=list(p.map(one,[(f,out) for f in sorted(glob.glob(D+'/*.parquet'))]))
    r=pd.DataFrame(r,columns=['e','conflict','dups','rows']); print(r.sum(numeric_only=True).to_dict()); print('conflict share',r.conflict.sum()/max(r.dups.sum(),1)); print(r[r.conflict>r.dups*.05].tail(5))
