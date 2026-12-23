import random

from growlm import data as D


def test_targets_are_next_answer_tokens():
    tok, r = D.load_tokenizer(), random.Random(0)
    pairs = [D.sample(t, r) for t in D.TASKS]
    x, y = D.batch(tok, pairs)
    for i, (p, a) in enumerate(pairs):
        sel = (y[i] != -100).nonzero().flatten()
        assert y[i, sel].tolist() == tok.encode(a).ids + [D.EOS]
        assert (x[i, sel + 1] == y[i, sel]).all()


def test_outputs_match_python():
    r = random.Random(1)
    for t in D.TASKS:
        for _ in range(200):
            p, a = D.sample(t, r)
            assert p.endswith(D.MARK) and a.endswith("\n")
            assert D.run(p[:-len(D.MARK)]) == a


def test_replay_only_picks_earlier_stages():
    r = random.Random(2)
    assert {D.pick_task(0, r) for _ in range(100)} <= set(D.STAGES[0][1])
    allowed = set(D.STAGES[0][1]) | set(D.STAGES[1][1])
    assert {D.pick_task(1, r) for _ in range(500)} == allowed
