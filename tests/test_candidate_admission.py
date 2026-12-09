from src.game.admission import admit_pairs

class MockEvaluator:
    def __init__(self, reject=False):
        self.reject = reject
        self.calls = 0
    def predict(self,premises,hypotheses):
        rows = []
        for _ in premises:
            self.calls += 1
            label = 'neutral' if self.reject and self.calls == 6 else 'entailment'
            rows.append({'label':label,'scores':{'entailment':0.1 if label=='neutral' else 0.9}})
        return rows

def main():
    pair = {'id':'test-01','category':'basic','anchor':'The shop closed.','candidate_a':'The shop shut.','candidate_b':'The store closed.'}
    for reject in (False,True):
        evaluator = MockEvaluator(reject)
        result = admit_pairs([pair],evaluator,batch_size=4)[0]
        assert evaluator.calls == 6
        assert result['admitted'] == (not reject)
        print('Rejection test: PASS' if reject else 'Admission test: PASS')
    try:
        admit_pairs([pair,pair],MockEvaluator())
    except ValueError:
        print('Duplicate ID test: PASS')
    else:
        raise AssertionError('Duplicate ID accepted.')

if __name__ == '__main__':
    main()
