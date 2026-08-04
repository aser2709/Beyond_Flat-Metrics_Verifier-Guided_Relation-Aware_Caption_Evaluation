import json, sys
from pathlib import Path
p = Path(sys.argv[1])
data = json.load(open(p, encoding='utf-8'))
items = data.items() if isinstance(data, dict) else enumerate(data)
aug_rows = []
for k, row in items:
    id2info = row.get('id2info', {})
    s = json.dumps(id2info, ensure_ascii=False)
    if 'stage08r12a_v5_relation_augmented_generator' in s:
        aug_rows.append((k, len(row.get('itc', [])), len(row.get('itm', [])), len(row.get('grounded_phrase_idxs', [])), len(row.get('phrases', []))))
print('rows', len(data))
print('augmented_rows', len(aug_rows))
print('first_augmented_rows', aug_rows[:10])
if not aug_rows:
    raise SystemExit('No augmented rows found')
