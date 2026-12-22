import sys,glob,os,numpy as np,pandas as pd
D,I=sys.argv[1:3]; fs=sorted(glob.glob(D+'/*.parquet')); m=pd.read_csv(I+'/NIFTY_1m.csv',index_col=0,parse_dates=True).close
x=pd.read_parquet(fs[100]); print(os.path.basename(fs[100]),x.shape); print(x.dtypes.to_string()); print(x.head(2).to_string()); print(x.timestamp.min(),x.timestamp.max(),sorted(x.strike.unique())[:3],sorted(x.strike.unique())[-3:])
rows=[]
for f in fs:
    x=pd.read_parquet(f); e=pd.Timestamp(os.path.basename(f)[:10]); t=x.timestamp
    t=t.dt.tz_convert('Asia/Kolkata').dt.tz_localize(None) if t.dt.tz is not None else t
    x=x.assign(t=t); last=x[x.t.dt.normalize()==e]; r=dict(exp=e,rows=len(x),days=x.t.dt.normalize().nunique(),first=x.t.min(),strikes=x.strike.nunique(),h0=x.t.dt.hour.min(),h1=x.t.dt.hour.max(),dup=int(x.duplicated(['t','strike','option_type']).sum()),bad=int(((x.high<x.low)|(x.close<=0)).sum()))
    # put-call parity against the independent Angel One index, at 11:00 each day
    q=x[(x.t.dt.hour==11)&(x.t.dt.minute==0)].pivot_table(index=['t','strike'],columns='option_type',values='close').dropna().reset_index()
    if len(q):
        c=[k for k in q.columns if str(k).upper().startswith('C')][0]; p=[k for k in q.columns if str(k).upper().startswith('P')][0]
        q['s']=m.reindex(q.t).values; q=q[(q.strike/q.s-1).abs()<.01]; r['par']=((q.strike+q[c]-q[p])/q.s-1).median()*1e4
    z=last[(last.t.dt.hour==15)&(last.t.dt.minute==29)]
    if len(z) and e in m.index.normalize():
        s=m[str(e.date())].iloc[-1]; cp=z.option_type.str.upper().str[0]; intr=np.where(cp=='C',np.maximum(s-z.strike,0),np.maximum(z.strike-s,0)); near=(z.strike-s).abs()<400
        r['set']=np.abs(z.close-intr)[near].median()
    rows.append(r)
r=pd.DataFrame(rows); r.to_csv(I+'/../hf/check.csv',index=False)
print(len(r),'files; hours',r.h0.min(),r.h1.max(),'dups',r.dup.sum(),'bad',r.bad.sum()); print(r[['rows','days','strikes','par','set']].describe().round(2).to_string())
print('odd:'); print(r[(r.par.abs()>40)|(r.days<4)|(r.strikes<20)|(r['set']>15)][['exp','rows','days','strikes','par','set']].head(40).to_string())
print('missing in',r.par.isna().sum(),r['set'].isna().sum())
