import argparse
import json
from collections import Counter
from pathlib import Path
from src.game.admission import admit_pairs
from scripts.evaluation.evaluate_semantics import SemanticEvaluator, MODEL_NAME


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch-size',type=int,default=8)
    parser.add_argument('--limit',type=int)
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error('Positive values required.')
    base = Path('experiments/datasets')
    pairs = json.loads((base/'candidate_pairs.json').read_text(encoding='utf-8'))
    if args.limit is not None:
        pairs = pairs[:args.limit]
    if not pairs:
        raise ValueError('Empty dataset.')
    rows = admit_pairs(pairs,SemanticEvaluator(),args.batch_size)
    accepted = [r for r in rows if r['admitted']]
    suffix = '_test' if args.limit is not None else ''
    report = {'model':MODEL_NAME,'rule':'six entailment labels','total':len(rows),'admitted':len(accepted),'results':rows}
    Path('experiments/results',f'candidate_admission{suffix}.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    (base/f'admitted_pairs{suffix}.json').write_text(json.dumps([{k:r[k] for k in ('id','category','anchor','candidate_a','candidate_b')} for r in accepted],indent=2),encoding='utf-8')
    print('Final summary:')
    print(f'Admitted: {len(accepted)}/{len(rows)}')
    print('By category:',dict(Counter(r['category'] for r in accepted)))
    print('Rejected IDs:',[r['id'] for r in rows if not r['admitted']])

if __name__ == '__main__':
    main()
