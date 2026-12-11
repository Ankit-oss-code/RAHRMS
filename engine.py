import math
import re
import sqlite3
from collections import Counter
from pathlib import Path

ROWS = [line.split('|') for line in Path(__file__).with_name('policies.txt').read_text(encoding='utf8').splitlines()]
DOCS = {key: (title, section, clause) for key, title, section, clause, *_ in ROWS}
YEAR = '2026-12-31'


def database():
    db = sqlite3.connect(':memory:')
    db.row_factory = sqlite3.Row
    db.execute('CREATE TABLE staff(id TEXT PRIMARY KEY, department TEXT, balance INTEGER, confirmed_on TEXT)')
    db.executemany('INSERT INTO staff VALUES(?,?,?,?)', [
        (f'E{i:03}', ['Sales', 'Finance', 'Engineering', 'Operations'][i % 4],
         None if i % 10 == 0 else i % 9,
         '2027-02-01' if i % 4 == 0 else '2026-06-01')
        for i in range(1, 41)])
    return db


def personal(db, actor, target):
    if not actor or actor != target:
        return 'Access denied.'
    row = db.execute('SELECT * FROM staff WHERE id=?', (actor,)).fetchone()
    if not row or not row['confirmed_on']:
        return 'Eligibility unknown. Contact HR.'
    if row['confirmed_on'] > YEAR:
        return '0 days. Probation continues past year-end.'
    if row['balance'] is None:
        return 'Balance missing. Contact HR.'
    balance = row['balance']
    return f'{min(balance, 4)} days. Your unused balance is {balance} days and the policy limit is 4.'


STOP = set('i a an are am is my me of do can the on where when who does after to up what how many much in if for from and with by per be should at before within through may must'.split())


def tokens(s):
    return [w for w in re.findall('[a-z0-9]+', s.lower()) if w not in STOP]


class Search:
    def __init__(self, dense=False):
        self.keys = list(DOCS)
        texts = [' '.join([k, *DOCS[k]]) for k in self.keys]
        self.counts = [Counter(tokens(t)) for t in texts]
        self.avg = sum(c.total() for c in self.counts) / len(texts)
        self.df = Counter(w for c in self.counts for w in c)
        self.model = None
        if dense:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',
                                             device='cpu', local_files_only=True)
            self.index = self.model.encode(texts, normalize_embeddings=True)

    def rank(self, q, mode='BM25', vector=None):
        words = set(tokens(q))
        if not words:
            return []
        def score(c):
            norm = 1.5 * (.25 + .75 * c.total() / self.avg)
            return sum(math.log((len(self.keys)+1)/(self.df[w]+.5)) *
                       c[w]*2.5/(c[w]+norm) for w in sorted(words) if c[w])
        scores = [score(c) for c in self.counts]
        if mode != 'BM25':
            if vector is None:
                vector = self.model.encode(q, normalize_embeddings=True)
            sims = self.index @ vector
            if mode == 'Vector':
                scores = list(sims)
            elif mode == 'Hybrid':
                peak = max(scores) or 1
                scores = [.5*s/peak + .5*v for s,v in zip(scores,sims)]
            else:
                raise ValueError(mode)
        return [k for k,s in sorted(zip(self.keys,scores), key=lambda p:-p[1])
                if s > (0 if mode == 'BM25' else .25)]
