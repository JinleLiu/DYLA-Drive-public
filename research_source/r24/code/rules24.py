"""Selection uses the original legal set, realized history, current tracks and candidate previews."""
from priority_rule import choose as priority_select
from held_jerk_rule import choose as jerk_select, predicted_peak
from contact24 import contact_sets


def select(arm, event, previews, actors, prior):
    native = event['native']
    modes = event['eligible']
    contacts = contact_sets(previews, actors, event['vehicle'])
    safe = {m: contacts[m] <= contacts[native] for m in modes}
    distinct = {m: any(d['distinct'] and {d['a'], d['b']} == {native, m}
                       for d in event['differences']) for m in modes}
    common = (native, modes, event['groups'], event['protected'], False, safe, distinct)
    scores = {}
    if arm in ('J1', 'Shadow'):
        scores = {m: predicted_peak(prior, previews[m], event['vehicle'][2]) for m in modes}
    choices = {}
    if arm in ('S10', 'Shadow'):
        choices['S10'], used = priority_select(*common)
        assert used
    if scores:
        choices['J1'], used = jerk_select(*common, scores)
        assert used
    return choices, dict(contacts={m: sorted(ids) for m, ids in contacts.items()}, safe=safe,
                         distinct=distinct, peaks=scores, realized_prior=list(prior), choices=choices)
