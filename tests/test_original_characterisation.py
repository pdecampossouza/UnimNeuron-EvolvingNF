"""Characterisation of known historical behaviours. These PASS on the pinned original.
They are not assertions of correct behaviour and must not run against replacements.
"""
import ast
import hashlib
import os
from pathlib import Path
from typing import Any, List, Tuple
import numpy as np
import pytest
from ENF_UnimNeuron_Safe import EvolvingNeuroFuzzyUnimSafe as Safe
from ENF_UnimNeuron_PA import EvolvingNeuroFuzzyUnimPA as PA
from enhanced.protocol import controlled_stream, prequential

ROOT = Path(__file__).resolve().parents[1]
BLOBS = {
    'ENF_UnimNeuron_Safe.py':'a2ab8eb3c36249eb6c3cdd1cbc92db25c9fad532',
    'ENF_UnimNeuron_PA.py':'beff64f036e020215e59ffae4524d168524720e2',
    'exp_sota_comparison.py':'16c4fc444d770efc68b72bceb80c69a5a1c00850',
    'exp_ablation.py':'c8a04c2c98309c615a9669867afdabb2a3b3be9c',
}

@pytest.mark.parametrize('name',BLOBS)
def test_original_blob_hash(name):
    b = (ROOT/name).read_bytes()
    assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==BLOBS[name]


def functions_from_original(*names):
    tree = ast.parse((ROOT/'exp_sota_comparison.py').read_text(encoding='utf-8'))
    env = dict(np=np, os=os, Any=Any, List=List, Tuple=Tuple)
    selected = [n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert {n.name for n in selected} == set(names)
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(ROOT/'exp_sota_comparison.py'),'exec'),env)
    return env


def populated_safe(cap, n):
    m = Safe(2,2,max_rules=cap, tau_merge=.7)
    for i in range(n):
        m._create_rule(np.array([i*.001,0.]),0,sigma=1.)
        m.rules[-1].support=10
    return m

@pytest.mark.parametrize('cap',[3,5,None])
def test_001_merging_blocked(cap):
    n = 6 if cap is None else cap
    m = populated_safe(cap,n)
    m._create_rule(np.array([.005,0.]),1,sigma=1.)
    count=len(m.rules)
    m._maybe_merge_last_rule()
    assert len(m.rules)==count
    if cap is None:
        assert m.rules[-1].support==1
    else:
        assert count<=m.min_rules_for_merge

@pytest.mark.parametrize('cap',[10,20])
def test_002_old_rule_inadvertently_merged(cap):
    m=populated_safe(cap,cap)
    resident=list(m.rules)
    m._create_rule(np.array([.006,0.]),1,sigma=1.)
    assert all(a is b for a,b in zip(resident,m.rules))
    m._maybe_merge_last_rule()
    assert len(m.rules)==cap-1
    assert all(r is not resident[-1] for r in m.rules)

@pytest.mark.parametrize('klass,key,value',[(Safe,'safe_threshold',100.),(Safe,'min_firing_for_update',100.),
    (Safe,'drift_sensitivity',0.),(PA,'use_PA_I',False),(PA,'margin_threshold',100.),(PA,'decay_rate',100.)])
def test_003_008_inert_kwargs(klass,key,value):
    X,y,_=controlled_stream(n=180,seed=8)
    a,b=klass(2,2,max_rules=5),klass(2,2,max_rules=5,**{key:value})
    assert not hasattr(b,key)
    assert np.array_equal(prequential(a,X,y)[0],prequential(b,X,y)[0])


def test_005_pa_intermediate_eviction():
    m=PA(2,2,max_rules=3)
    for i in range(3): m._create_rule(np.array([i*.3,0.]),sigma=.2)
    m._ensure_W_dim()
    for r,s in zip(m.rules,[10,1,20]): r.support=s
    m.W=np.array([[9.,-9.],[1.,-1.],[2.,-2.],[3.,-3.]])
    W=m.W.copy(); old=list(m.rules)
    m._create_rule(np.array([.9,0.]),sigma=.2); m._ensure_W_dim()
    assert m.rules[0] is old[0] and m.rules[1] is old[2]
    assert np.array_equal(m.W,W)  # row of removed rule is wrongly attached to survivor
    assert not np.array_equal(m.W[2], W[3])


def test_006_export_fixed_conjunction(tmp_path):
    f=functions_from_original('export_rules_best_effort','_topk_indices_by_weight','_linguistic_term')
    m=Safe(2,2);m._create_rule(np.array([.5,.5]),0,sigma=.2)
    f['export_rules_best_effort'](m,'baseline',str(tmp_path),['x1','x2'])
    assert ' AND ' in (tmp_path/'rules_baseline.txt').read_text()
    acts,_=m._compute_rule_activations_and_dists(np.array([.5,.5]))
    assert acts[0]>.5  # OR at the center, not AND


def test_007_future_suffix_changes_past_scaling():
    f=functions_from_original('min_max_scale')['min_max_scale']
    A=np.array([[0.],[1.],[2.],[3.]])
    B=np.array([[0.],[1.],[2.],[300.]])
    assert not np.array_equal(f(A)[0][:3], f(B)[0][:3])


def test_009_stored_relevance_unchanged():
    m=Safe(2,2,max_rules=1)
    m.partial_fit(np.array([[.25,.25]]),np.array([0]));r=m.rules[0];r.support=100
    X,y,_=controlled_stream(n=49,seed=42,scenario='stationary')
    initial=r.w.copy()
    m.partial_fit(X,y)
    assert m.rules[0] is r
    assert np.array_equal(r.w,initial)
    assert not np.allclose(m.current_feature_weights,initial)

@pytest.mark.parametrize('klass,key,v1,v2',[(Safe,'random_state',1,99),(PA,'random_state',1,99),
    (PA,'tau_merge',.01,.99)])
def test_011_013_determinism_and_inert_pa_tau(klass,key,v1,v2):
    X,y,_=controlled_stream(n=200,seed=3)
    a,b=klass(2,2,max_rules=5,**{key:v1}),klass(2,2,max_rules=5,**{key:v2})
    assert np.array_equal(prequential(a,X,y)[0],prequential(b,X,y)[0])
    for r,s in zip(a.rules,b.rules):
        assert np.array_equal(r.center,s.center) and r.support==s.support
    if klass is PA: assert np.array_equal(a.W,b.W)


def test_010_unconditional_missing_import():
    tree=ast.parse((ROOT/'exp_sota_comparison.py').read_text())
    assert any(isinstance(n,ast.ImportFrom) and n.module=='enfs_uni0_evolving' for n in tree.body)
    assert not (ROOT/'enfs_uni0_evolving.py').exists()


def test_004_012_generator_configuration_static():
    # Config inspection only: this does not execute River.
    for name in ['exp_sota_comparison.py','exp_ablation.py']:
        tree=ast.parse((ROOT/name).read_text())
        calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
               and n.func.attr in ('Agrawal','RandomRBFDrift')]
        agr=[n for n in calls if n.func.attr=='Agrawal']
        rbf=[n for n in calls if n.func.attr=='RandomRBFDrift']
        assert len(agr)>=2 and len(rbf)>=1
        assert all('classification_function' not in {k.arg for k in n.keywords} for n in agr)
        assert all(not n.keywords and not n.args for n in rbf)
