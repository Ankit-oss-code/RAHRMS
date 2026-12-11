import sys
from engine import ROWS, Search, database, personal

queries = [(key,q) for key,_,_,_,*qs in ROWS for q in qs]
# Hand-labelled outcomes, including probation, missing data and zero balances.
expected = [1,2,3,0,4,4,4,0,0,None,2,0,4,4,4,0,4,0,1,0,3,4,4,0,4,4,0,0,2,None]


def run(dense=False):
    db = database()
    assert len(queries)==60 and len(ROWS)==12
    assert db.execute('SELECT count(*) FROM staff').fetchone()[0]==40
    for i,days in enumerate(expected,1):
        actor = f'E{i:03}'
        reply = personal(db,actor,actor)
        assert reply.startswith('Balance missing' if days is None else f'{days} days.'), (actor,reply)
        assert personal(db,actor,'E040')=='Access denied.'
    print('30 personal carry-forward checks and 30 cross-account checks passed.')
    search = Search(dense)
    modes = ['BM25']
    vectors = [None]*len(queries)
    if dense:
        modes += ['Vector','Hybrid']
        vectors = search.model.encode([q for _,q in queries],normalize_embeddings=True)
    for mode in modes:
        ranks = [(key,search.rank(q,mode,v)) for (key,q),v in zip(queries,vectors)]
        print(mode, 'top-1 hits',sum(key in r[:1] for key,r in ranks), '/',len(ranks))
        for k in [3,5,8,10]:
            recall = sum(key in r[:k] for key,r in ranks)/len(ranks)
            print(f'K={k} precision={recall/k:.3f} recall={recall:.3f} F1={2*recall/(k+1):.3f}')


if __name__ == '__main__':
    run('--dense' in sys.argv)
