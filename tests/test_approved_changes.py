import numpy as np
import pytest
from enhanced import ENFUnimSafeEnhanced as Safe, ENFUnimPAEnhanced as PA
from enhanced.models_conservative import ENFUnimSafeEnhanced as Core
from enhanced.protocol import controlled_stream
from enhanced.experiment import make_model,operator,evaluate,read_stream

@pytest.mark.parametrize('cap',[3,5,10,20,None])
def test_merge_before_eviction_budget(cap):
    m=Safe(2,2,max_rules=cap)
    n=3 if cap is None else cap
    # Force geometry far apart and make every resident established.
    for j in range(n):
        m._create_rule(np.array([10.*j,0.]),0,sigma=.5)
        m.rules[-1].support=8
    ids=[r.rule_id for r in m.rules];last=m.rules[-1];before=last.center.copy()
    m._create_rule(before+np.array([.01,0.]),1,sigma=.5)
    assert m.n_rules_==n and [r.rule_id for r in m.rules]==ids
    assert last.support==9 and np.allclose(last.center,(8*before+before+[.01,0])/9)
    assert m.event_counts['merge']==1 and m.event_counts['creation_absorbed']==1
    assert m.event_counts['creation_rejected']==0 and not m._maybe_merge_last_rule()

@pytest.mark.parametrize('reason',['far','young','disabled_by_floor'])
def test_no_ineligible_merge(reason):
    m=Safe(2,2,max_rules=3,min_rules_for_merge=10 if reason=='disabled_by_floor' else 2)
    for j in range(3):
        m._create_rule(np.array([10.*j,0.]),0,sigma=.5)
        m.rules[-1].support=1 if reason=='young' else 8
    m._create_rule(np.array([100. if reason=='far' else 20.01,0.]),1,sigma=.5)
    assert m.n_rules_==3 and m.event_counts['merge']==0

@pytest.mark.parametrize('seed',[31,32])
def test_weights_are_refreshed_exactly_after_label(seed):
    m=Safe(2,2,max_rules=1);m.partial_fit(np.array([[.25,.25]]),np.array([0]));r=m.rules[0];r.support=100
    X,y,_=controlled_stream(99,seed,'stationary');m.partial_fit(X[:48],y[:48]);assert m.K==49
    assert np.array_equal(r.w,[.5,.5]);m.predict(X[48:49]);assert np.array_equal(r.w,[.5,.5]);m.partial_fit(X[48:49],y[48:49]);assert m.K==50
    assert r is m.rules[0] and np.array_equal(r.w,m.current_feature_weights) and not np.shares_memory(r.w,m.current_feature_weights)
    assert not np.array_equal(r.w,[.5,.5]);assert m.event_counts['relevance_refresh']==1
    m.partial_fit(X[49:],y[49:]);assert m.K==100 and m.event_counts['relevance_refresh']==2

@pytest.mark.parametrize('cap',[3,5,10,20,None])
def test_compatibility_and_invariants(cap):
    X,y,_=controlled_stream(250,5)
    a=Safe(2,2,max_rules=cap,min_rules_for_merge=5,min_support_for_merge=10,min_candidate_support=10,merge_before_eviction=False,refresh_existing_weights=False)
    b=Core(2,2,max_rules=cap)
    p,r,_=evaluate(a,X,y,20);q,s,_=evaluate(b,X,y,20)
    assert np.array_equal(p,q) and np.array_equal(r,s)
    m=Safe(2,2,max_rules=cap)
    for x,label in zip(X,y):
        e=m.explain_one(x);assert e['prediction']==e['reconstructed_prediction']
        m.partial_fit(x[None,:],np.array([label]));assert cap is None or m.n_rules_<=cap
        assert len({r.rule_id for r in m.rules})==m.n_rules_
    c=m.event_counts;assert c['creation_attempt']==c['creation_admitted']+c['creation_rejected']+c['creation_absorbed']

@pytest.mark.parametrize('name',['Safe-original','Safe-corrected','Safe-Enhanced','PA-original','PA-Enhanced'])
def test_no_w_and_operator_restoration(name):
    import ENF_UnimNeuron_Safe as sm
    original=sm.unim_aggregate
    X,y,_=controlled_stream(120,1);m,_=make_model(name,2,2,5,'NO_W')
    with operator('FIXED_AND'):assert sm.unim_aggregate([.1,.9])==.1
    assert sm.unim_aggregate is original
    evaluate(m,X,y,20);assert all(np.array_equal(r.w,np.ones(2)) for r in m.rules)

def test_calibration_vocabulary_not_from_future():
    rows=[({'x':0.},0),({'x':1.},1),({'x':.5},2)]
    with pytest.raises(ValueError,match='New class'):read_stream(rows,3,2)

def test_pa_does_not_invent_feature_relevance_estimator():
    X,y,_=controlled_stream(120,3);m=PA(2,2,max_rules=5);evaluate(m,X,y,20)
    assert all(np.array_equal(r.w,np.ones(2)) for r in m.rules)

def test_relevance_tracks_change_in_relevant_attribute():
    m=Safe(2,2,max_rules=1);rng=np.random.default_rng(99)
    x=rng.random((400,2));y=np.r_[x[:200,0]>.5,x[200:,1]>.5].astype(int)
    m.partial_fit(x[:200],y[:200]);first=m.rules[0].w.copy()
    m.partial_fit(x[200:],y[200:]);second=m.rules[0].w.copy()
    assert first[0]>first[1] and second[1]>second[0]

@pytest.mark.parametrize('dataset',['ConceptDrift_Agrawal','RandomRBFDrift_synth','Sine_synth'])
def test_optional_actual_river_streams(dataset):
    pytest.importorskip('river')
    from enhanced.experiment import river_dataset,read_stream
    a=river_dataset(dataset,42);b=river_dataset(dataset,42)
    X,y,_,_=read_stream(a,400,200);Z,z,_,_=read_stream(b,400,200)
    assert np.array_equal(X,Z) and np.array_equal(y,z)
    m,_=make_model('Safe-Enhanced',X.shape[1],2,5)
    from enhanced.protocol import PrefixMinMax
    p,r,_=evaluate(m,PrefixMinMax(200).fit(X).transform(X),y,200)
    assert len(p)==400 and np.max(r)<=5
