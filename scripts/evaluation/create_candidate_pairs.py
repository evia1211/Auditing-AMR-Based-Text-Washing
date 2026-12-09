import json
from pathlib import Path

# Synthetic controlled paraphrases; A and B are not real author identities.
TEMPLATES = {
'basic': ('The {x} opens at {n} AM on {d}.','On {d}, the {x} opens at {n} AM.','Opening time for the {x} on {d} is {n} AM.'),
'quantity': ('The {x} purchased {n} chairs on {d}.','On {d}, the {x} bought {n} chairs.','A purchase of {n} chairs was made by the {x} on {d}.'),
'range': ('Between {n} and {m} volunteers attended the {x} meeting on {d}.','On {d}, between {n} and {m} volunteers attended the {x} meeting.','Attendance by volunteers at the {x} meeting on {d} ranged from {n} to {m}.'),
'negation': ('The {x} did not publish its report on {d}.','On {d}, the {x} did not release its report.','The report was not published by the {x} on {d}.'),
'temporal': ('The {x} inspected the equipment before repairing it on {d}.','Before repairing the equipment on {d}, the {x} inspected it.','The equipment was inspected by the {x} prior to its repair on {d}.'),
'entity': ('The {x} lent {n} tables to the {y} on {d}.','On {d}, the {x} loaned {n} tables to the {y}.','The {y} borrowed {n} tables from the {x} on {d}.'),
'causal': ('The {x} canceled its outdoor meeting on {d} because of heavy rain.','Because of heavy rain, the {x} canceled its outdoor meeting on {d}.','Heavy rain caused the {x} to cancel its outdoor meeting on {d}.'),
'conditional': ('The {x} permits entry only if visitors show identification.','Visitors may enter the {x} only if they show identification.','Showing identification is required for visitors to enter the {x}.'),
'uncertainty': ('The {x} estimates that approximately {n} people will attend the event on {d}.','According to the {x}, about {n} people are expected to attend the event on {d}.','The estimated attendance for the event on {d}, according to the {x}, is approximately {n} people.'),
'paragraph': ('The {x} opened a new office on {d}. It hired {n} employees for that office.','On {d}, the {x} opened a new office. It recruited {n} employees for the office.','A new office was opened by the {x} on {d}. The {x} hired {n} employees for this office.')
}
ENTITIES = ['museum','library','community center','clinic','school','research institute','arts council','training center']
DAYS = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday','Monday']

def main():
    rows = []
    for c,(anchor,a,b) in TEMPLATES.items():
        for i,x in enumerate(ENTITIES):
            n = i+8 if c=='basic' else 12+i*7
            if c=='basic': n = 7+i%5
            values = dict(x=x,y=ENTITIES[(i+3)%8],n=n,m=n+6,d=DAYS[i])
            rows.append(dict(id=f'{c}-{i+1:03d}',category=c,anchor=anchor.format(**values),candidate_a=a.format(**values),candidate_b=b.format(**values)))
    path = Path('experiments/datasets/candidate_pairs.json')
    path.write_text(json.dumps(rows,indent=2),encoding='utf-8')
    print(f'Saved {len(rows)} candidate pairs to {path}')

if __name__ == '__main__':
    main()
