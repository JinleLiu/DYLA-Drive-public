"""Install only the shared high-level selector. The planner, gates, tracker and fallback stay frozen."""
from pathlib import Path
from time import perf_counter
from fourthplan.r8_quality import selectable_modes
from fourthplan.r9_facts import capture,instrument

def install(pl,method,model_dir=Path('r9/models/main')):
    from fourthplan.r9_gain import GainPredictor
    from fourthplan.r9_pair import rule
    from r5_io import sha
    model,_,suffix=method.partition('-')
    seed,_,intervention=suffix.partition('-')
    predict=None
    if model=='Ridge9':
        from r9_ridge import Ridge
        file=model_dir/'ridge.json'
        predict=Ridge.load(file);pl.r9_checkpoint=dict(path=str(file),sha256=sha(file))
    elif model not in ('Zero9','DirectRule'):
        model={'Shuffled9':'Shuffle','Rule9':'Program'}.get(model,model)
        file=model_dir/(model+'-'+seed+'.pt')
        predict=GainPredictor(file,intervention or 'predicted');pl.r9_checkpoint=dict(path=str(file),sha256=sha(file))
    instrument(pl)
    original=pl.select_option;pl.r9_decisions=[]
    def select(features,method):
        reference,fixed=original(features,'Fixed')
        eligible=selectable_modes(features,pl.enforce_gates)
        if model=='Zero9' or len(eligible)==1:
            pl.r9_decisions.append(dict(tick=pl._iteration,reference=reference,chosen=reference,eligible=eligible,estimate={reference:0.},seconds=0.))
            return reference,{m:0. for m in eligible}
        start=perf_counter()
        actions,actors=capture(pl.r9_input,features,pl.r9_preview)
        if model=='DirectRule':
            gains={reference:0.}
            for j in eligible:
                if j!=reference:
                    ans=rule(actions[reference],actions[j]);gains[j]=ans['confidence'] if ans['preference']=='right' else 0.
            chosen=max([reference]+sorted(m for m in eligible if m!=reference),key=gains.get);concepts=[]
        else:
            chosen,gains,concepts=predict.predict(actions,eligible,reference)
        pl.r9_decisions.append(dict(tick=pl._iteration,reference=reference,chosen=chosen,eligible=eligible,estimate=gains,
                               fixed_scores=fixed,concepts=concepts,actor_slots=actors,facts=actions,seconds=perf_counter()-start))
        return chosen,gains
    pl.select_option=select
    return pl
