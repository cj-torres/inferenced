"""Bounded, disposable execution-cost observations; never model input/output."""
import json
import math
import os
from pathlib import Path
import tempfile
import time
from .protocol import strict_loads
from .registry import ID


class Measurements:
    def __init__(self, state_dir):
        self.path = Path(state_dir)/'measurements.json'
        self.records = {}
        self.degraded = False
        try:
            if self.path.exists():
                if self.path.is_symlink() or self.path.stat().st_size > 1024**2:
                    raise ValueError('invalid measurement cache')
                doc = strict_loads(self.path.read_text())
                if set(doc) != {'version','records'} or doc['version'] != 2 or not isinstance(doc['records'],dict) or len(doc['records']) > 256:
                    raise ValueError('invalid measurement cache')
                for key, row in doc['records'].items():
                    if not isinstance(row,dict) or not isinstance(key,str) or not ID.fullmatch(key) or set(row)-{'load','interactive','background'}:
                        raise ValueError('invalid measurement identity')
                    if any(not isinstance(xs,list) or len(xs)>64 or any(not isinstance(x,list) or len(x)!=2 or any(type(v) not in (int,float) or not math.isfinite(v) for v in x) or not 0<x[1]<=3600000 or not 0<x[0]<=time.time()+60 for x in xs) for xs in row.values()):
                        raise ValueError('invalid observations')
                self.records = doc['records']
        except (OSError,ValueError,TypeError,RecursionError):
            self.degraded = True
            self.records = {}

    def observe(self, execution, kind, milliseconds):
        if kind not in ('load','interactive','background') or not math.isfinite(milliseconds) or not 0<milliseconds<=3600000:
            return
        if execution not in self.records and len(self.records)>=256:
            self.records.pop(next(iter(self.records)))
        xs=self.records.setdefault(execution,{}).setdefault(kind,[])
        xs.append([time.time(),milliseconds])
        del xs[:-64]

    def estimate(self, entry):
        perf=dict(entry['performance'])
        for kind,xs in self.records.get(entry['certificate']['execution_id'],{}).items():
            fresh=[row[1] for row in xs if time.time()-row[0]<=7*86400]
            if len(fresh)<(1 if kind=='load' else 8):continue
            values=sorted(fresh)
            perf['load_ms' if kind=='load' else kind+'_p95_ms']=values[math.ceil(.95*len(values))-1]
        return entry | {'performance':perf}

    def save(self):
        temporary=None
        try:
            fd,temporary=tempfile.mkstemp(prefix='.measurements-',dir=self.path.parent)
            with os.fdopen(fd,'w') as stream:
                json.dump({'version':2,'records':self.records},stream,allow_nan=False,separators=(',',':'))
                stream.flush();os.fsync(stream.fileno())
            os.replace(temporary,self.path)
        except OSError:
            self.degraded=True
        finally:
            if temporary:
                try:Path(temporary).unlink(missing_ok=True)
                except OSError:self.degraded=True
