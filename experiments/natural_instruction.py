"""Build natural instruction cohorts with preserved base requests and human references."""
import gzip
import json
import random
import re
from collections import Counter
from pathlib import Path

from datasets import load_dataset
from experiments.prepare_big_teacher import NO_ROBOTS, VERIFIED_IF, REVISIONS
from finetune.data import file_sha256, prompt_key, read_jsonl, write_json, write_jsonl
from finetune.prepare_data import load_benchmark_prompts

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "natural_instruction_results"
# Complete suffixes only. The source prompt is preserved verbatim for native examples.
RULES = {
    "quote": "Wrap your entire response with double quotation marks.",
    "no_comma": "In your entire response, refrain from the use of any commas.",
    "no_exclamation": "In your entire response, refrain from the use of ! (i.e. exclamation marks) as punctuation and in general.",
    "title": "Your answer must contain a title, wrapped in double angular brackets, such as <<poem of joy>>.",
    "lower": "Your entire response should be in English, and in all lowercase letters. No capital letters are allowed.",
    "paragraphs": "Use exactly two paragraphs separated by a blank line.",
    "end": "End the response with the exact words 'In closing.'",
    "first": "Start the response with the exact label 'Answer:'.",
}
CATEGORIES = ["Open QA", "Closed QA", "Extract", "Classify", "Brainstorm", "Summarize", "Rewrite", "Generation"]


def checks(rules, text):
    a = text.strip()
    flags = dict(quote=len(a)>1 and a.startswith('"') and a.endswith('"'),
                 no_comma=',' not in a, no_exclamation='!' not in a,
                 title=bool(re.search(r'<<[^<>\n]+>>', a)), lower=a.islower(),
                 paragraphs=len(re.split(r'\n\s*\n',a))==2,
                 end=a.endswith("In closing."), first=a.startswith("Answer:"))
    return [bool(a) and flags[k] for k in rules]


def rule_reward(row, text, weight):
    flags = checks(row["rules"], text)
    full = all(flags)
    return full, (0.0 if full else weight * sum(flags) / len(flags))


def suffix_rules(s):
    rules = []
    while s.strip():
        s = s.strip()
        match = next((k for k,v in RULES.items() if s.startswith(v)),None)
        if match is None:
            return []
        s = s[len(RULES[match]):]
        rules.append(match)
    return rules


def main():
    revisions = json.loads((ROOT/'plans/pool_manifest.json').read_text())['revisions']
    blocker = load_benchmark_prompts(revisions)
    dev = read_jsonl(ROOT/'instruction_grpo_results/dev.jsonl')
    exclude = {r['id'] for r in dev}
    seen = {prompt_key(r['prompt'].rsplit('\n\n',1)[0]) for r in dev}
    for p in (ROOT/'instruction_grpo_results').glob('*.jsonl'):
        for row in read_jsonl(p):
            exclude.add(row.get('source_id',row['id']))
    for p in ROOT.rglob('*.jsonl.gz'):
        for row in map(json.loads,gzip.open(p)):
            if row.get('task')=='instruction':
                exclude.update([row.get('id'),row.get('source_id')])
                if row.get('messages'):
                    seen.add(prompt_key(row['messages'][0]['content'].split('\n\n')[0]))
    originals = {}
    for r in load_dataset(NO_ROBOTS,revision=REVISIONS[NO_ROBOTS],split='train'):
        q=r['prompt'].strip()
        if (len(r['messages'])==2 and r['category'] in CATEGORIES and 30<=len(q)<=3200
                and len(r['messages'][1]['content'].split())<=320 and not blocker.overlaps(q)
                and 'robots:'+r['prompt_id'] not in exclude and prompt_key(q) not in seen):
            originals[q]=r
    native = {}
    verified = load_dataset(VERIFIED_IF,revision=REVISIONS[VERIFIED_IF],split='train')
    for r in verified:
        if 'no_robots' not in r['id'] or 'verified-if:'+r['id'] in exclude:continue
        prompt=r['messages'][0]['content'].strip()
        for q in originals:
            if not prompt.startswith(q):continue
            rules=suffix_rules(prompt[len(q):])
            if 1<=len(rules)<=3 and len(set(rules))==len(rules) and all(checks(rules,r['messages'][-1]['content'])):
                native[q]=(r['id'],prompt,rules)
            break
    rng=random.Random(27185); rows=[]; used=set()
    for ix in range(224):
        category=CATEGORIES[ix%8]; depth=1+ix%3
        candidates=[q for q,r in originals.items() if r['category']==category and q not in used]
        preferred=[q for q in candidates if q in native and len(native[q][2])==depth]
        # Avoid appending incompatible formatting to requests that already specify an output layout.
        plain=[q for q in candidates if not re.search(r'\b(?:json|paragraphs?|bullet|headings?|all caps|lowercase|uppercase|exactly|only respond|only output)\b',q,re.I)]
        q=rng.choice(sorted(preferred or plain)); used.add(q); r=originals[q]
        if q in preferred:
            verified_id,prompt,rules=native[q]
        else:
            verified_id=None
            rules=rng.sample(['no_comma','no_exclamation','title','paragraphs','end','first','quote','lower'],depth)
            while ({'quote','end'}<=set(rules) or {'quote','first'}<=set(rules) or
                   ('lower' in rules and bool({'first','end'}&set(rules))) or
                   (category in ('Classify','Extract') and 'paragraphs' in rules)):
                rules=rng.sample(list(RULES),depth)
            prompt=q+'\n\n'+' '.join(RULES[k] for k in rules)
        rows.append(dict(id='robots:'+r['prompt_id'],dataset=NO_ROBOTS,split='train',task='instruction',
                         category=category,request=q,reference=r['messages'][1]['content'],
                         verified_id=verified_id,rules=rules,prompt=prompt))
    train,probe=rows[:192],rows[192:];rng.shuffle(train)
    for name,data in [('train',train),('probe',probe),('dev',dev)]:
        write_jsonl(OUT/(name+'.jsonl'),data)
    write_json(OUT/'manifest.json',dict(seed=27185,revisions={k:REVISIONS[k] for k in [NO_ROBOTS,VERIFIED_IF]},
        categories=Counter(r['category'] for r in train),depths=Counter(len(r['rules']) for r in train),
        native_verified_train=sum(bool(r['verified_id']) for r in train),
        files={n:file_sha256(OUT/n) for n in ['train.jsonl','probe.jsonl','dev.jsonl']}))


if __name__ == '__main__':
    main()
