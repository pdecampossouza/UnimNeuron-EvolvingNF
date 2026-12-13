import numpy as np
import pytest
from ENF_UnimNeuron_Safe import EvolvingNeuroFuzzyUnimSafe as Safe
from ENF_UnimNeuron_PA import EvolvingNeuroFuzzyUnimPA as PA
from enhanced.models_conservative import ENFUnimSafeEnhanced as ES, ENFUnimPAEnhanced as EP
from enhanced import PrefixMinMax, controlled_stream, prequential, stream_hash, render_explanation

CAPS=[3,5,10,20,None]

@pytest.mark.parametrize('victim',[0,1,2,None])
def test_pa_atomic_alignment(victim):
    m=EP(2,2,max_rules=3)
    for i in range(3): m._create_rule(np.array([i*.3,0.]),sigma=.2)
    old=list(m.rules)
    for i,r in enumerate(old):r.support=1 if i==victim else 10
    m.W=np.array([[9.,-9.],[1.,-1.],[2.,-2.],[3.,-3.]])
    W=m.W.copy()
    m._create_rule(np.array([.9,0.]),sigma=.2)
    assert np.array_equal(m.W[0],W[0])
    if victim is None:
        assert all(a is b for a,b in zip(m.rules,old)); assert np.array_equal(m.W,W)
        assert m.event_counts['creation_rejected']==1
    else:
        assert all(r is not old[victim] for r in m.rules)
        assert np.array_equal(m.W,np.vstack([np.delete(W,victim+1,axis=0),[0.,0.]]))
        assert m.event_counts['eviction']==1
    assert m.W.shape==(4,2)

@pytest.mark.parametrize('cap',CAPS)
def test_merge_reachable_with_explicit_existing_guard_configuration(cap):
    # Diagnostic only, not recommended defaults. Compare exactly with original.
    old=Safe(2,2,max_rules=cap,min_rules_for_merge=1,min_support_for_merge=1)
    m=ES(2,2,max_rules=cap,min_rules_for_merge=1,min_support_for_merge=1)
    for a in (old,m):
        a._create_rule(np.array([0.,0.]),0,sigma=1.)
        a.rules[0].support=10
        a._create_rule(np.array([.001,0.]),1,sigma=1.)
        a._maybe_merge_last_rule()
        assert len(a.rules)==1 and a.rules[0].support==11
    assert m.event_counts['merge']==1
    assert np.array_equal(m.rules[0].center,old.rules[0].center)
    assert np.array_equal(m.rules[0].class_counts,old.rules[0].class_counts)
    assert m.rules[0].sigma==old.rules[0].sigma
    assert not m._maybe_merge_last_rule() # consumed once

@pytest.mark.parametrize('cap',CAPS)
def test_default_support_barrier_is_retained_and_documented(cap):
    m=ES(2,2,max_rules=cap)
    n=6 if cap is None else cap
    for i in range(n):
        m._create_rule(np.array([i*.001,0.]),0,sigma=1.)
        m.rules[-1].support=10
    ids=[r.rule_id for r in m.rules]
    m._create_rule(np.array([.002,0.]),0,sigma=1.)
    m._maybe_merge_last_rule()
    assert m.event_counts['merge']==0
    assert [r.rule_id for r in m.rules][:n]==ids
    if cap is not None:assert m.event_counts['creation_rejected']==1

@pytest.mark.parametrize('cap',[10,20])
def test_rejected_new_rule_does_not_trigger_old_merge(cap):
    m=ES(2,2,max_rules=cap)
    for i in range(cap):
        m._create_rule(np.array([i*.001,0.]),0,sigma=1.)
        m.rules[-1].support=10
    old=[r.rule_id for r in m.rules]
    m._create_rule(np.array([.005,0.]),1,sigma=1.)
    m._maybe_merge_last_rule()
    assert [r.rule_id for r in m.rules]==old
    assert m.event_counts['creation_rejected']==1 and m.event_counts['merge']==0


@pytest.mark.parametrize('klass,key',[(ES,'safe_threshold'),(ES,'min_firing_for_update'),(ES,'drift_sensitivity'),
    (EP,'use_PA_I'),(EP,'margin_threshold'),(EP,'decay_rate'),(EP,'tau_merge'),(ES,'typo'),(EP,'typo')])
def test_strict_configuration(klass,key):
    with pytest.raises(TypeError):klass(2,2,**{key:0.})

@pytest.mark.parametrize('klass',[ES,EP])
@pytest.mark.parametrize('key,value',[('retention_policy','fifo'),('merge_policy','adapted'),('relevance_update','global_refresh'),('grace_period',25),('local_relevance',True)])
def test_extensions_are_not_part_of_core_api(klass,key,value):
    with pytest.raises(TypeError):klass(2,2,**{key:value})

@pytest.mark.parametrize('klass',[ES,EP])
@pytest.mark.parametrize('cap',CAPS)
def test_real_training_invariants_and_fidelity(klass,cap):
    X,y,_=controlled_stream(n=160,seed=4)
    m=klass(2,2,max_rules=cap,event_log_size=50)
    for t,(x,label) in enumerate(zip(X,y)):
        d=m.explain_one(x)
        assert d['prediction']==d['reconstructed_prediction']==m.predict(x[None,:])[0]
        m.partial_fit(x[None,:],np.array([label]))
        ids=[r.rule_id for r in m.rules]
        assert len(set(ids))==len(ids)
        if cap is not None:assert m.n_rules_<=cap
        if klass is EP:assert m.W.shape==(m.n_rules_+1,2)
    assert len(m.events)<=50
    assert m.event_counts['creation_attempt']==m.event_counts['creation_admitted']+m.event_counts['creation_rejected']+m.event_counts['creation_absorbed']

@pytest.mark.parametrize('klass',[ES,EP])
def test_explanation_regimes_and_neutral(klass):
    m=klass(2,2,max_rules=3)
    m.partial_fit(np.array([[0.,0.]]),np.array([0]))
    r=m.rules[0];r.sigma=1.;r.w=np.ones(2)
    for x,reg in [(np.array([0.,0.]),'OR'),(np.array([4.,4.]),'AND'),(np.array([0.,4.]),'COMP')]:
        assert m.explain_one(x)['rules'][0]['regime']==reg
        assert 'not a fixed conjunction' in render_explanation(m,x)
    r.w[:]=0
    d=m.explain_one(np.array([0.,0.]))['rules'][0]
    assert d['all_neutral'] and d['regime']=='COMP' and d['activation']==m.e


def test_relevance_creation_time_unchanged():
    X,y,_=controlled_stream(n=49,seed=42,scenario='stationary')
    m=ES(2,2,max_rules=1)
    m.partial_fit(np.array([[.25,.25]]),np.array([0]));r=m.rules[0];r.support=100
    initial=r.w.copy();m.partial_fit(X,y)
    assert m.rules[0] is r
    assert np.array_equal(r.w,initial)
    assert not np.array_equal(r.w,m.current_feature_weights)

def test_prefix_invariance_and_prequential():
    X,y,_=controlled_stream(n=160,seed=3)
    B=X.copy();B[100:]*=100.
    a=PrefixMinMax(20).fit(X);b=PrefixMinMax(20).fit(B)
    assert np.array_equal(a.transform(X[:100]),b.transform(B[:100]))
    for klass in (ES,EP):
        p,_=prequential(klass(2,2,max_rules=5),a.transform(X),y,prefix=20)
        q,_=prequential(klass(2,2,max_rules=5),b.transform(B),y,prefix=20)
        assert np.array_equal(p[:100],q[:100]) and np.all(p[:20]==-1)
    assert stream_hash(X,y)!=stream_hash(B,y)
    assert stream_hash(X,y)==stream_hash(*controlled_stream(n=160,seed=3)[:2])


def test_prequential_order_no_current_label():
    class Spy:
        def __init__(self):self.t=0;self.n_rules_=0
        def predict(self,X):return np.array([self.t])
        def partial_fit(self,X,y):self.t+=1
    pred,_=prequential(Spy(),np.ones((10,2)),np.zeros(10,dtype=int),prefix=2)
    assert np.array_equal(pred[2:],np.arange(2,10))


def test_recurrent_concept_is_conditional_not_only_seed():
    X,y,c=controlled_stream(n=1200,seed=1)
    assert np.all(y==(X[np.arange(len(y)),c]>=.5))
    assert np.mean((X[:,0]>=.5)!=(X[:,1]>=.5))>.4
    assert np.all(c[:400]==0) and np.all(c[400:800]==1) and np.all(c[800:]==0)


def test_no_eviction_parity():
    X,y,_=controlled_stream(n=100,seed=4)
    for baseline,enhanced in [(Safe,ES),(PA,EP)]:
        a,b=baseline(2,2,max_rules=None),enhanced(2,2,max_rules=None)
        p,ra=prequential(a,X,y);q,rb=prequential(b,X,y)
        assert np.array_equal(p,q) and np.array_equal(ra,rb)
        if baseline is PA:assert np.array_equal(a.W,b.W)


@pytest.mark.parametrize('klass',[ES,EP])
def test_truthful_numeric_export(klass,tmp_path):
    from enhanced import export_rules
    import json
    m=klass(2,2)
    m.partial_fit(np.array([[.3,.5]]),np.array([0]))
    f=tmp_path/'rules.json';report=export_rules(m,f)
    assert json.loads(f.read_text())==report
    assert report['rules'][0]['rule_id']==0
    assert 'observation-dependent' in report['aggregation']
    assert set(report['conditions'])=={'AND-like','OR-like','COMP-like'}
    if klass is EP:assert report['bias']==m.W[0].tolist()

def test_predict_does_not_change_structural_events():
    for cls in (ES,EP):
        m=cls(2,2,max_rules=3)
        X,y,_=controlled_stream(100,33)
        m.partial_fit(X,y)
        counters=m.event_counts.copy(); events=list(m.events)
        m.predict(X);m.explain_one(X[0]);m.predict(X)
        assert counters==m.event_counts and events==list(m.events)
