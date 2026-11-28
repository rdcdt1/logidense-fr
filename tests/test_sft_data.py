from eval.datasets import make_logic_mc
from eval.sft_data import make_sft_dataset
from eval.symbolic import parse_logic_mc, parse_symbolic_chain, verify_symbolic_chain


def test_sft_dataset_all_valid():
    ex = make_sft_dataset(20, seed=0)
    assert len(ex) == 20
    items = {
        it["id"]: it
        for it in make_logic_mc(20, seed=0, max_depth=16, distractors=6, branching=8)
    }
    for e in ex:
        it = items[e["id"]]
        completion = e["messages"][-1]["content"]
        assert e["messages"][-1]["role"] == "assistant"
        facts, start = parse_logic_mc(it["question"])
        steps, ans = parse_symbolic_chain(completion)
        target = it["choices"][it["valid"].index(it["gold"])]
        ok, reason = verify_symbolic_chain(facts, steps, start, target)
        assert ok, reason
        assert ans == it["gold"]