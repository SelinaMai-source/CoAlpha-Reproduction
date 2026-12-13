"""Bind a development prefix and the Qlib price/range actually used by an account."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from .data import KEYS
from .state import Blocked, digest


def prefix_identity(inputs, calendar, cutoff):
    mask=inputs.date.le(pd.Timestamp(cutoff))
    rows=inputs.loc[mask].sort_values(KEYS).reset_index(drop=True)
    days=pd.DatetimeIndex(calendar)
    days=days[days<=pd.Timestamp(cutoff)]
    columns={name:str(rows[name].dtype) for name in rows}
    content=pd.util.hash_pandas_object(rows,index=False).to_numpy(dtype="<u8")
    return {"last":str(pd.Timestamp(cutoff).date()),"rows":len(rows),"columns":columns,
            "contents_sha256":sha256(content.tobytes()).hexdigest(),
            "calendar_sha256":digest(days.strftime("%Y-%m-%d").tolist())}


def require_prefix(inputs, calendar, previous):
    if previous is None or prefix_identity(inputs,calendar,previous["last"])!=previous:
        raise Blocked("BLOCKED_DATA_IDENTITY","Historical prices, membership or calendar differ from discovery")


def provider_identity(provider, universe, benchmark, through):
    provider=Path(provider)
    end=pd.Timestamp(through).date().isoformat()
    cal=provider/"calendars/day.txt"
    members=provider/"instruments"/f"{universe}.txt"
    features=provider/"features"
    if not (cal.is_file() and members.is_file() and features.is_dir()):
        raise Blocked("BLOCKED_DATA_IDENTITY","Qlib provider calendar, membership or features missing")
    days=[line.split()[0] for line in cal.read_text().splitlines() if line.strip()]
    historic=[d for d in days if d<=end]
    if not historic:
        raise Blocked("BLOCKED_DATA_IDENTITY","No provider sessions in the bound interval")
    ranges=[]
    for row in members.read_text().splitlines():
        if not row.strip():
            continue
        name,start,finish=row.split()[:3]
        if start<=end:
            ranges.append([name.lower(),start,min(finish,end)])
    folders={f.name.lower():f for f in features.iterdir() if f.is_dir()}
    price_hashes={}
    for name in sorted({r[0] for r in ranges}|{benchmark.lower()}):
        if name not in folders:
            raise Blocked("BLOCKED_DATA_IDENTITY","A member or the benchmark is missing from the Qlib provider")
        for path in sorted(folders[name].glob("*.day.bin")):
            with path.open("rb") as handle:
                raw=handle.read(4)
                if len(raw)!=4:
                    raise Blocked("BLOCKED_DATA_IDENTITY","Truncated Qlib feature header")
                start=int(np.frombuffer(raw,dtype="<f4")[0])
                if start<0 or start>=len(days):
                    raise Blocked("BLOCKED_DATA_IDENTITY","Invalid Qlib binary calendar index")
                if start<len(historic):
                    bound=handle.read((len(historic)-start)*4)
                    price_hashes[f"{name}/{path.name}"]=sha256(raw+bound).hexdigest()
    if f"{benchmark.lower()}/close.day.bin" not in price_hashes:
        raise Blocked("BLOCKED_DATA_IDENTITY","Benchmark close has no fingerprint for this range")
    return {"through":end,"calendar_sha256":digest(historic),"members_sha256":digest(sorted(ranges)),
            "features_sha256":digest(price_hashes),"feature_files":len(price_hashes),
            "benchmark":benchmark}
