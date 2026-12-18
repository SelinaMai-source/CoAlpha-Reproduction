"""Independently re-express the publication's executable examples on licensed data."""

from pathlib import Path

import pandas as pd

from .data import KEYS, MEMBER_SCOPE, paper_panel
from .factor import Factor, Sandbox
from .fitness import metrics
from .paper import data_files, dataset_spec, qlib, rolling
from .snapshot import provider_identity
from .state import Blocked, file_hash, write

FORMULAS = {
    "figure1_talib_ema10_30": ("close",30,30,"""
def phase_angle(df):
    close = df.close.dropna().astype(float)
    fast = talib.EMA(close,timeperiod=10)
    slow = talib.EMA(close,timeperiod=30)
    raw = np.arctan2(fast-slow,fast+slow+np.finfo(float).eps)
    return pd.Series(raw,index=close.index).reindex(df.index)
"""),
    "control_sma10_30": ("close",30,None,"""
def moving_average_control(df):
    fast=df.close.rolling(10).mean()
    slow=df.close.rolling(30).mean()
    return np.arctan2(fast-slow,fast+slow+np.finfo(float).eps)
"""),
    "listing1": ("high close volume",1,None,"""
def inverse_volume_move(df):
    return (df.high-df.close)/(df.volume+1e-9)
"""),
    "listing2": ("high low volume",1,None,"""
def inverse_volume_range(df):
    return (df.high-df.low)/(df.volume+1e-9)
"""),
    "listing3": ("open close volume",1,None,"""
def scaled_body_impact(df):
    return np.tanh((df.close-df["open"]).abs()/(df.volume*df.close+1e-9))
"""),
    "listing4": ("low close volume",48,48,"""
def cycle_support(df):
    r=np.log(df.close/df.close.shift(1))
    v=np.log(df.volume/df.volume.shift(1))
    ew=r.ewm(halflife=20,adjust=False)
    slopes=ew.cov(v)/(v.ewm(halflife=20,adjust=False).var()+1e-9)
    fast=df.close.ewm(span=12,adjust=False).mean()
    slow=df.close.ewm(span=48,adjust=False).mean()
    lowref=df.low.ewm(span=30,adjust=False).mean()
    return (df.low/(lowref+1e-9))*(slopes/(1+slopes.abs()))*(fast/np.sqrt(fast**2+slow**2+1e-9))
"""),
    "listing5": ("open close volume",252,252,"""
def pressure_dependence(df):
    pressure=(df.close-df["open"]).abs()*np.log1p(df.volume)
    peak=df.close.rolling(252,min_periods=1).max()
    loss=(peak-df.close)/(peak+1e-12)
    corr=np.log(df.close+1e-12).diff().rolling(20).corr(np.log(df.volume+1e-12).diff())
    return pressure.rolling(10).median()*np.arctanh(corr.clip(-.999,.999))*np.tanh(loss.ewm(span=8,adjust=False).mean())
"""),
}

LISTING6_INPUTS=("factor_herd_corr_retvol_20d","factor_herd_fisher_20d_rollingwinsor",
                 "factor_drawdown_steadiness_energy_tanh_regime_10d")
LISTING6_CODE="""
def gated_synergy(df):
    eps=np.finfo(float).eps
    core=np.tanh(df.factor_herd_corr_retvol_20d*df.factor_herd_fisher_20d_rollingwinsor)
    move=df.close-df["open"]
    gate=np.sign(move)*np.tanh(move/(df.close.rolling(20,min_periods=1).std()+eps))
    body=move/(df.high-df.low+eps)
    mad=body.rolling(20,min_periods=10).apply(lambda w:np.median(np.abs(w-np.median(w))),raw=False)
    return (core*df.factor_drawdown_steadiness_energy_tanh_regime_10d*gate/(1+mad)).ewm(span=10,adjust=False).mean()
"""


def example(name):
    if name=="listing6":
        fields="close open high low "+" ".join(LISTING6_INPUTS)
        window,warmup,code=20,20,LISTING6_CODE
    else:
        fields,window,warmup,code=FORMULAS[name]
    return Factor(code.strip()+"\n",name,tuple(fields.split()),window,dependency="recursive" if warmup else "finite",
                  warmup=warmup,initialization="fixed_origin" if warmup else None,stock_scope="instrument")


def run(root, profile, dataset, destination):
    out=root/".local/paper-examples-audit"
    out.mkdir(exist_ok=True,parents=True)
    prices, sessions, meta=data_files(root,profile,dataset)
    # Refresh the limited real diagnostic directly from the identical authorized provider.
    provider=Path(meta["provider"])
    spec=dataset_spec(root,dataset)
    begin,end="2016-01-01","2022-01-14"
    before=provider_identity(provider,spec["universe"],spec["benchmark"],end)
    raw=out/"sample.parquet"
    qlib(root,out,"export",provider,spec,begin,end,raw)
    bars=pd.read_parquet(raw)
    calendar=pd.read_parquet(raw.with_suffix(".calendar.parquet")).date
    start=calendar.iloc[0]
    first=bars.loc[bars.date.eq(start)&bars.member&~bars.paused.fillna(True)]
    candidates=bars[~bars.quote_missing & ~bars.paused.fillna(True)].groupby("instrument_id").size()
    subset=candidates.reindex(first.instrument_id).sort_index().sort_values(ascending=False,kind="stable").head(60).index
    bars=bars[bars.instrument_id.isin(subset)]
    panel=paper_panel(bars,calendar,10)
    frame=panel.features(scoped=True)
    engine=Sandbox(root)
    engine.probe()
    research=[]
    training=panel.known("2017-01-01","2020-06-30",asof="2020-07-01")
    columns=frame[KEYS+[MEMBER_SCOPE]].copy()
    for name in FORMULAS:
        factor=example(name)
        values,check=engine.validate_values(factor,frame,enforce_window=True)
        train=values.merge(training,on=KEYS,validate="one_to_one")
        research.append({"name":name,"status":"COMPUTED_IN_ISOLATED_SANDBOX",
                         "definition":factor.registered(),"coverage":check,"train_actual":metrics(train,use_mi=True)})
        columns=columns.merge(values.rename(columns={"value":name}),on=KEYS,validate="one_to_one")
    columns=columns.loc[columns[MEMBER_SCOPE]].merge(panel.labels,on=KEYS,validate="one_to_one")
    samples=list(FORMULAS)
    split={"train":["2017-01-01","2020-06-30"],"test":["2021-01-01","2021-12-01"]}
    pred=rolling(columns,calendar,split,samples,estimator="Ridge",step=126)
    forecasts=out/"predictions.parquet"
    pred.to_parquet(forecasts,index=False)
    net_path=out/"account.parquet"
    qlib(root,out,"backtest",provider,spec,*split["test"],net_path,input=forecasts,benchmark=spec["benchmark"])
    assert provider_identity(provider,spec["universe"],spec["benchmark"],end)==before
    account=pd.read_parquet(net_path)
    excess=(account["return"]-account["bench"]-account["cost"]).dropna()
    sd=excess.std()
    summary={"status":"COMPLETE","classification":"AUTHORIZED_DATA_COMPUTATION_AND_ACCOUNT_DIAGNOSTIC",
             "model_calls":0,"generated_factors":0,"source_slice_sha256":file_hash(raw),"provider_fingerprint":before,
             "stock_count":len(subset),"prediction_rows":len(pred),"account_days":len(excess),
             "benchmark":spec["benchmark"],"predictions_sha256":file_hash(forecasts),"account_sha256":file_hash(net_path),
             "cost_sum":float(account.cost.sum()),"aer":float(excess.mean()*252),
             "information_ratio":float(excess.mean()/sd*252**.5),"split":split,
             "published_formulas":research,
             "listing6":{"status":"PUBLIC_INFORMATION_INCOMPLETE","missing":list(LISTING6_INPUTS),
                         "composition_available":True},
             "original_evolution_trace":"PUBLIC_INFORMATION_INCOMPLETE"}
    write(destination,summary)
    return summary
