"""M2-M5 tests: retrievers, context packing, the mock generator, the policy, and a toy run.

Everything runs offline on the toy fixture; installed-package repositories are only used
by the milestone scripts.
"""

from __future__ import annotations

import pytest

from contextopti.config import Config, load_config
from contextopti.eval.metrics import edit_similarity, exact_match, levenshtein, paired_bootstrap
from contextopti.generate import GroundedOracle, Vocab
from contextopti.optimize import Candidate, pack
from contextopti.policy import Decision, HeuristicPolicy, select_context
from contextopti.rank import rrf
from contextopti.retrieve.semantic import BM25Index, JaccardIndex, chunk_file, subtokens
from contextopti.retrieve.structure import Cursor, StructureRetriever, ego_distances
from contextopti.train import fit_logistic, group_folds

CHECKOUT = "function:shop.services.order_service.OrderService.checkout"
ORDER_SERVICE = "shop/services/order_service.py"


# -- M2: chunking and lexical retrieval -----------------------------------


def test_chunks_follow_size_and_stride():
    lines = ["line %d" % i for i in range(45)]
    chunks = chunk_file("a.py", lines, size=20, overlap=10)
    assert [(c.start, c.end) for c in chunks] == [(1, 20), (11, 30), (21, 40), (31, 45)]
    with pytest.raises(ValueError):
        chunk_file("a.py", lines, size=10, overlap=10)


def test_subtokens_split_snake_and_camel_case():
    assert subtokens("get_orderById") == ["get", "order", "by", "id"]


@pytest.mark.parametrize("index_cls", [BM25Index, JaccardIndex])
def test_lexical_retrievers_rank_matches_and_never_return_the_query_file(index_cls):
    chunks = chunk_file("pay.py", ["def charge_card(amount):", "    return amount"], 20, 10)
    chunks += chunk_file("user.py", ["def get_user(user_id):", "    pass"], 20, 10)
    chunks += chunk_file("me.py", ["charge_card(amount)"], 20, 10)
    index = index_cls(chunks)
    found = index.retrieve("total = charge_card(amount)", exclude_file="me.py", top_k=5)
    assert found[0].file == "pay.py"
    assert all(c.file != "me.py" for c in found)


# -- M3: packing and structure retrieval ----------------------------------


def test_pack_respects_budget_dedupes_and_skips_what_does_not_fit():
    big = Candidate("big", "a.py", "x" * 400, "structure")
    small = Candidate("small", "b.py", "y = 1", "structure")
    chosen = pack([big, small, small], budget=20)
    assert [c.id for c in chosen] == ["small"]
    assert sum(c.tokens for c in chosen) <= 20


def test_rrf_rewards_agreement():
    a, b, c = (Candidate(i, "f.py", i, "semantic") for i in "abc")
    assert [x.id for x in rrf([a, b], [b, c])][0] == "b"


def _sources(fixture_repo):
    return {
        p.relative_to(fixture_repo).as_posix(): p.read_text(encoding="utf-8").splitlines()
        for p in fixture_repo.rglob("*.py")
    }


def test_structure_walk_ignores_code_the_cursor_has_not_written_yet(graph):
    # Line 26 is `self.payments.charge(...)`: its own call edge must not be visible.
    cursor = Cursor(ORDER_SERVICE, 26)
    dist, _, _ = ego_distances(graph, cursor, graph.node(CHECKOUT), 1)
    charge = "function:shop.services.payment_service.PaymentService.charge"
    assert charge not in dist
    # ...but the collaborator wired up in __init__ is one hop out.
    assert dist["class:shop.services.payment_service.PaymentService"] == 1


def test_structure_retrieval_returns_other_files_hop_ordered_with_signatures(graph, fixture_repo):
    retriever = StructureRetriever(graph, _sources(fixture_repo))
    cands = retriever.retrieve(Cursor(ORDER_SERVICE, 26), graph.node(CHECKOUT), 2)
    assert cands and all(c.file != ORDER_SERVICE for c in cands)
    assert [c.hop for c in cands] == sorted(c.hop for c in cands)
    payment = next(c for c in cands if c.id.endswith("PaymentService"))
    assert "def charge(self, user_id, order_id, amount):" in payment.text
    assert "validate_amount(amount)" not in payment.text  # skeleton, no bodies
    fn = next(c for c in cands if c.id.startswith("function:"))
    assert retriever.signature(fn).text.lstrip().startswith("def ")
    assert retriever.signature(fn).tokens <= fn.tokens


# -- generator and metrics -------------------------------------------------


def test_grounded_oracle_needs_the_name_in_the_prompt():
    gen = GroundedOracle(compositional=False)
    target = "self.payments.charge(order.user_id, amount)"
    local = Vocab("def checkout(self, order, amount):\n    self.payments = order.user_id\n")
    assert gen.unknown_names(target, local, ()) == {"charge"}
    assert gen.complete(target, local, ()) != target
    with_context = Vocab("def charge(self, user_id, order_id, amount):", local)
    assert gen.complete(target, with_context, ()) == target


def test_grounded_oracle_knows_python_and_external_modules():
    gen = GroundedOracle(compositional=False)
    local = Vocab("import os\nx = 1\n")
    assert gen.unknown_names("y = len(os.path.join(x))", local, {"os"}) == {"y"}
    assert gen.unknown_names('s = f"{x}"', local, ()) == {"s"}


def test_compositional_mode_guesses_names_from_prompt_subtokens():
    local = Vocab("order_id = 1\nget = None\n")
    assert GroundedOracle(True).unknown_names("x = get_order(order_id)", local, ()) == {"x"}
    assert "get_order" in GroundedOracle(False).unknown_names("x = get_order(order_id)", local, ())


def test_metrics():
    assert levenshtein("kitten", "sitting") == 3
    assert edit_similarity("abc", "abc") == 1.0
    assert edit_similarity("abcd", "abce") == 0.75
    assert exact_match(" a ", "a") == 1.0
    diff, lo, hi = paired_bootstrap([1, 1, 0, 1], [0, 1, 0, 0], n=200, seed=0)
    assert diff == 0.5 and lo <= diff <= hi


# -- M4: policy and training -----------------------------------------------


def test_policy_gates_on_cross_file_edges_and_sizes_budget_by_evidence():
    policy = HeuristicPolicy(max_hops=2, min_cross_file_edges=1, tok_call=256, tok_import=128)
    assert policy.decide({"g_xf_edges": 0}) == Decision(False)
    assert policy.decide({"g_xf_edges": 1, "g_xf_callees": 1}) == Decision(True, 2, 256)
    assert policy.decide({"g_xf_edges": 1, "g_xf_callees": 0}) == Decision(True, 2, 128)


def test_select_context_keeps_dependencies_that_add_new_names():
    local = Vocab("x = get_user(1)\n")
    known = Candidate("a", "a.py", "def get_user(uid):", "structure", hop=1, via="dep")
    new = Candidate("b", "b.py", "def charge(amount):", "structure", hop=1, via="dep")
    caller = Candidate("c", "c.py", "def refund(amount):", "structure", hop=1, via="use")
    far = Candidate("d", "d.py", "def settle(amount):", "structure", hop=3, via="dep")
    assert [c.id for c in select_context([known, new, caller, far], 2, local)] == ["b"]


def test_logistic_gate_learns_a_separable_signal():
    X = [[0.0], [0.1], [0.2], [0.9], [1.0], [1.1]]
    model = fit_logistic(X, [0, 0, 0, 1, 1, 1])
    assert model.prob([1.0]) > 0.5 > model.prob([0.0])


def test_group_folds_keep_a_group_together():
    folds = group_folds(["a", "a", "b", "c", "c"], 2, seed=1)
    assert folds[0] == folds[1] and folds[3] == folds[4]


# -- end to end on the toy fixture ----------------------------------------


@pytest.fixture(scope="module")
def toy_bench():
    from contextopti.eval.harness import Bench

    data = load_config().as_dict()
    data["eval"] = dict(data["eval"], heldout_repos=[], max_eval_n=60,
                        repos=[{"name": "toy_shop", "path": "data/fixtures/toy_repo"}])
    return Bench(Config(data), quiet=True)


def test_toy_bench_runs_every_system_within_budget(toy_bench):
    b = toy_bench
    assert {b.split[t.id] for t in b.tasks} <= {"dev", "val"}
    none = b.none()
    structure = b.structure(2, 512)
    policy = b.run_policy("contextopti", b.decisions())
    assert len(none) == len(structure) == len(policy) == len(b.tasks)
    assert all(o.tokens == 0 and not o.retrieved for o in none)
    assert all(o.tokens <= 512 for o in structure)
    assert all(o.tokens <= 256 for o in policy)
    # Retrieval only ever adds names, so it can never lose exact matches here.
    assert sum(o.em for o in structure) >= sum(o.em for o in none)
    assert any(o.retrieved for o in policy) and not all(o.retrieved for o in policy)
