"""Offline tests independent of the recorded numerical experiment."""
from itertools import combinations
import numpy as np

from reproduction.ablation_select import (PENALTY, decide, greedy, all_objectives,
    choices, minima, compute_rank_matrix)
from reproduction.ablation_order import doubled_midranks
from reproduction.ablation_stats import cell_values, random_law, strict_table, transition


def test_objective_exactness_and_nontrivial_greedy():
    f=np.array([[2,3,5,4,1],[2,5,1,3,4],[2,3,1,4,5],[3,1,5,2,4]],float)
    assert np.array_equal(compute_rank_matrix(f),f)
    optimum=min(f[:,ij].min(1).sum() for ij in combinations(range(5),2))
    assert optimum==6
    rank,_=decide(f,'rank_milp',2)
    err,_=decide(f,'greedy_rank',2)
    assert f[:,rank].min(1).sum()==optimum
    assert f[:,err].min(1).sum()==7
    assert err==[0,1]


def test_average_cost_milp_is_portfolio_objective():
    # Two personally weak specialists can be the best pair.
    f=np.array([[0,80,2,3],[1000,0,3,2],[0,PENALTY,3,4]],float)
    subset,_=decide(f,"favg",2)
    assert subset==[0,1] and f[:,subset].min(1).mean()==0
    assert decide(f,"top_mean",2)[0]!=subset


def test_stable_ties_and_midranks():
    f=np.array([[1.,1.,2.,4.],[2.,0.,0.,0.]])
    assert compute_rank_matrix(f).tolist()==[[1,2,3,4],[4,1,2,3]]
    assert doubled_midranks(f).tolist()==[[3,3,6,8],[8,4,4,4]]
    assert greedy(np.ones((3,5),dtype=int),3)==[0,1,2]


def test_pairing_preserves_order_within_arrival_batches():
    from reproduction.ablation_priority import sort_pool
    pool=(0,2,5,10,11,15,66,67,68,69)
    key=np.random.default_rng(8).permutation(70)
    mixed=sort_pool(pool,key,"mixed")
    assert mixed==sort_pool(pool,key,"midrank")
    subsets=[tuple(i for i in mixed if i//10==g) for g in (0,1,6)]
    assert sort_pool(pool,key,"older_first")==sum(subsets,())
    assert sort_pool(pool,key,"newer_first")==sum(reversed(subsets),())
    assert sort_pool(pool,np.arange(70),"older_first")==pool


def test_zero_reference_and_physical_improvement_conventions():
    a=cell_values([0,5,75,100,101,102,PENALTY],[0,0,100,100,100,100,400])
    np.testing.assert_allclose(a[:,1],[1,0,.75,1,100/101,100/102,0])
    assert a[:,2].tolist()==[1,0,0,1,1,0,0]
    assert a[:,3].tolist()==[1,1,1,1,1,1,0]
    assert a[:,4].tolist()==[1,0,1,1,1,0,0]


def test_random_exact_markov_matches_direct_first_step():
    rng=np.random.default_rng(1)
    m={"pools":[list(range(20)) for _ in range(6)]}
    f=rng.integers(0,35,(3,70))
    x=random_law(f,m,"rolling",np.array([5,1,6]))
    # Every first-round set, all instances, checked independently.
    lookup=choices(10)
    assert len(lookup)==184756
    observed=np.stack([f[i,:20][lookup].min(axis=1) for i in range(len(f))]).T
    np.testing.assert_allclose(x[1,:,0],observed.mean(axis=0),rtol=1e-12)
    np.testing.assert_array_equal(observed,minima(f,lookup))
    np.testing.assert_allclose(transition().sum(axis=1),1)


def test_random_exact_retention_over_six_rounds():
    f=np.full((1,70),77.)
    f[0,1]=7.
    meta={"pools":[list(range(20)) for _ in range(6)]}
    # The only good incumbent survives each successive draw with probability 1/2.
    r=random_law(f,meta,"rolling",np.array([7.]))
    np.testing.assert_allclose(r[:,0,0],[77-70*2**(-i) for i in range(7)])
    m=random_law(f,meta,"matched",np.array([7.]))
    np.testing.assert_allclose(m[1:,0,0],42)


def test_integer_cents_and_rank_objectives_against_exhaustive():
    f=np.random.default_rng(3).integers(0,225,(8,20)).astype(float)/100
    f[3,0]=PENALTY
    rank,costs=all_objectives(f,3)
    r=compute_rank_matrix(f)
    for i,c in enumerate(combinations(range(20),3)):
        assert rank[i]==r[:,c].min(axis=1).sum()
        assert costs[i]==round(f[:,c].min(axis=1).sum()*100)


def test_nominal_thresholds():
    strict=strict_table({"F":[[1,1,1,PENALTY]],"time":[[9.95,10.,10.01,None]]})
    assert strict.tolist()==[[1,1,PENALTY,PENALTY]]


def test_forced_member_distribution():
    from reproduction.ablation_diagnostics import condition_on_member
    # A54 arrives at round 5 and is kept in rounds 5 and 6 with probability 1/4.
    a=np.full((2,70),100.)
    a[0,53]=80.
    a[1,53]=0.
    p,yes,no=condition_on_member(a,np.array([80.,0.]),{},53)
    assert p==.25
    np.testing.assert_allclose(yes[:,0],[80,0])
    np.testing.assert_allclose(no[:,0],[100,100])
    np.testing.assert_allclose(yes[:,1],[1,1])
    np.testing.assert_allclose(no[:,1],[.8,0])


def test_shapley_interaction_and_sign():
    from reproduction.ablation_switch import shapley,label
    # Rounds 1 and 2 save 4 only jointly. Round 6 always costs 3.
    x=np.array([10.-4*((m&3)==3)+3*((m&32)>0) for m in range(64)])
    assert label(16)=="TTTTMT"
    np.testing.assert_allclose(shapley(x),[2.,2.,0.,0.,0.,-3.])
    np.testing.assert_allclose(shapley(x,False),[-2.,-2.,0.,0.,0.,3.])


def test_witness_rejects_separation_violation():
    import pytest
    from reproduction.ablation_verify import verify_independently
    example=dict(num_planes=2,num_runways=1,
        planes=[dict(earliest=0,latest=20,target=10,penalty_early=2,penalty_late=4)]*2,
        separation=[[0,4],[6,0]])
    schedule={1:dict(landing_time=8,runway=1),2:dict(landing_time=13,runway=1)}
    assert verify_independently(example,schedule)==(16.,1)
    schedule[2]["landing_time"]=11
    with pytest.raises(AssertionError):
        verify_independently(example,schedule)
