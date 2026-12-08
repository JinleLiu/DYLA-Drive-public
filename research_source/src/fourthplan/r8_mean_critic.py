"""Equal-weight scores from three already trained seeds, with the original numerical blend."""
from .r8_critic import Critic

class MeanCritic:
    def __init__(self,directory,method):
        family,suffix=method.split('-')
        assert family in ('Language','NoLanguage') and suffix=='Mean3'
        self.members=[Critic.load(directory,f'{family}-{s}') for s in (803,804,805)]

    def predict(self,features):
        scores=[member.predict(features) for member in self.members]
        return {mode:sum(row[mode] for row in scores)/len(scores) for mode in features}
