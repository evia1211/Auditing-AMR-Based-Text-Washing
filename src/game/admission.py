DIRECTIONS = [('anchor','candidate_a'),('candidate_a','anchor'),('anchor','candidate_b'),('candidate_b','anchor'),('candidate_a','candidate_b'),('candidate_b','candidate_a')]


def admit_pairs(pairs, evaluator, batch_size=8):
    if batch_size < 1:
        raise ValueError('Batch size must be positive.')
    results = []
    ids = set()
    for pair in pairs:
        if pair['id'] in ids:
            raise ValueError('Duplicate pair ID.')
        ids.add(pair['id'])
        texts = [pair[k] for k in ('anchor','candidate_a','candidate_b')]
        if any(not isinstance(t,str) or not t.strip() for t in texts):
            raise ValueError('Empty or invalid text.')
        if len(set(' '.join(t.lower().split()) for t in texts)) != 3:
            raise ValueError('Texts must be distinct.')
    jobs = [(i,a,b) for i in range(len(pairs)) for a,b in DIRECTIONS]
    checks = [[] for _ in pairs]
    for start in range(0,len(jobs),batch_size):
        batch = jobs[start:start+batch_size]
        predictions = evaluator.predict([pairs[i][a] for i,a,b in batch],[pairs[i][b] for i,a,b in batch])
        if len(predictions) != len(batch):
            raise RuntimeError('Unexpected prediction count.')
        for (i,a,b), prediction in zip(batch,predictions):
            checks[i].append({'premise':a,'hypothesis':b,**prediction})
    for pair, rows in zip(pairs,checks):
        results.append({**pair,'admitted':all(r['label']=='entailment' for r in rows),'min_entailment':min(r['scores']['entailment'] for r in rows),'checks':rows})
    return results
