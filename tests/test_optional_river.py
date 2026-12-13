import pytest
river=pytest.importorskip('river', reason='Optional River dependency not available')
from enhanced.river_streams import agrawal_drift, moving_rbf

def test_agrawal_distinct_and_seeded():
    a,b=agrawal_drift(8,position=100,width=30),agrawal_drift(8,position=100,width=30)
    assert a.stream.classification_function==0 and a.drift_stream.classification_function==2
    assert list(a.take(300))==list(b.take(300))

def test_rbf_nonzero_movement_seeded():
    a,b=moving_rbf(4),moving_rbf(4)
    assert a.change_speed>0 and a.seed_model is not None and a.seed_sample is not None
    assert list(a.take(300))==list(b.take(300))
