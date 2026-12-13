"""Paired chronological real-data prefixes. Raw archives not redistributed."""
from pathlib import Path
import zipfile,hashlib,gzip
import numpy as np
import pandas as pd
from enhanced.protocol import PrefixMinMax,stream_hash
N=4096; PREFIX=512

def load_real(directory):
    p=Path(directory); output=[]; manifest=[]
    for key,pattern in [('Electricity','electricity*.zip'),('Occupancy','occupancy*.zip'),('Metro','metro*.zip')]:
        paths=sorted(p.glob(pattern));assert len(paths)==1,(key,paths)
        path=paths[0];info={'dataset':key,'source_archive':path.name,'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
        with zipfile.ZipFile(path) as z:
            if key=='Electricity':
                d=pd.read_csv(z.open('electricity.csv'));info['raw_rows']=len(d);assert len(d)==45312
                d=d.iloc[:N].copy();assert d.date.is_monotonic_increasing
                features=['day','period','nswdemand','vicdemand','transfer'];labels=d['class'].map({'DOWN':0,'UP':1}).to_numpy();assert np.isfinite(labels).all()
                info.update(order='original file order; analyzed prefix monotone by normalized date',target='UP=1, DOWN=0; exclude date and contemporaneous price fields',excluded=['date','nswprice','vicprice'])
            elif key=='Occupancy':
                frames=[pd.read_csv(z.open(f),index_col=0) for f in ('datatest.txt','datatraining.txt','datatest2.txt')]
                d=pd.concat(frames,ignore_index=True);info['raw_rows']=len(d);assert len(d)==20560
                d['date']=pd.to_datetime(d.date);d=d.sort_values('date',kind='stable');info['duplicate_timestamps']=int(d.date.duplicated().sum());d=d.drop_duplicates('date',keep='first').iloc[:N].copy()
                features=['Temperature','Humidity','Light','CO2','HumidityRatio'];labels=d.Occupancy.to_numpy();info.update(order='three source splits concatenated, stable timestamp sort, first duplicate retained',target='Occupancy',first=str(d.date.iloc[0]),last=str(d.date.iloc[-1]))
            else:
                with gzip.GzipFile(fileobj=z.open('Metro_Interstate_Traffic_Volume.csv.gz')) as f:d=pd.read_csv(f)
                info['raw_rows']=len(d);assert len(d)==48204
                d['date_time']=pd.to_datetime(d.date_time);d=d.sort_values('date_time',kind='stable');info['duplicate_timestamps']=int(d.date_time.duplicated().sum());d=d.drop_duplicates('date_time',keep='first').copy()
                d['next_volume']=d.traffic_volume.shift(-1);ok=(d.date_time.shift(-1)-d.date_time==pd.Timedelta(hours=1))&(d.temp>0)
                d=d[ok].iloc[:N].copy();threshold=float(d.next_volume.iloc[:PREFIX].median());labels=(d.next_volume.to_numpy()>threshold).astype(int)
                h=d.date_time.dt.hour;w=d.date_time.dt.dayofweek
                d['hour_sin']=np.sin(2*np.pi*h/24);d['hour_cos']=np.cos(2*np.pi*h/24);d['weekday_sin']=np.sin(2*np.pi*w/7);d['weekday_cos']=np.cos(2*np.pi*w/7);d['is_holiday']=(d.holiday!='None').astype(float)
                features=['temp','rain_1h','snow_1h','clouds_all','traffic_volume','hour_sin','hour_cos','weekday_sin','weekday_cos','is_holiday']
                info.update(order='chronological unique hourly origins with observed exactly next-hour target; invalid zero Kelvin origins removed',target='next-hour volume > median of first 512 next-hour targets; label revealed by next origin',threshold=threshold,first=str(d.date_time.iloc[0]),last=str(d.date_time.iloc[-1]))
        raw=d[features].to_numpy(dtype=float);assert raw.shape[0]==N and np.isfinite(raw).all();assert set(labels)=={0,1}
        keep=np.ptp(raw[:PREFIX],axis=0)>0;info['constant_prefix_columns_dropped']=[f for f,k in zip(features,keep) if not k];info['features']=[f for f,k in zip(features,keep) if k]
        raw=raw[:,keep];scaler=PrefixMinMax(PREFIX).fit(raw);unclipped=scaler.transform(raw);x=np.clip(unclipped,0,1);y=np.asarray(labels,dtype=np.int64)
        info.update(n=N,prefix=PREFIX,d=x.shape[1],test_positive_fraction=float(y[PREFIX:].mean()),test_clipped_fraction=float(np.mean((unclipped[PREFIX:]<0)|(unclipped[PREFIX:]>1))),stream_sha256=stream_hash(x,y),calibration='first 512 only; constant-prefix columns removed, fixed min-max clipped to [0,1]')
        manifest.append(info);output.append((key,x,y))
    return output,manifest
