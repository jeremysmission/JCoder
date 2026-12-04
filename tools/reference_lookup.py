"""On-demand reference lookup for a local agent. Keyword mode loads no model."""
from pathlib import Path
import argparse,contextlib,json,os,sys

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))


def main():
    from core.paths import resolve_data_path
    from core.reference_search import search_references
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('query')
    parser.add_argument('--library',default='radar_verified')
    parser.add_argument('--db')
    parser.add_argument('--top',type=int,default=3)
    parser.add_argument('--max-chars',type=int,default=5000)
    parser.add_argument('--semantic',action='store_true')
    parser.add_argument('--forge-root',default=os.environ.get('JCODER_FORGE_ROOT'))
    parser.add_argument('--quality-catalog', default=os.environ.get('JCODER_SOURCE_QUALITY_CATALOG'),
                        help='Audited corrections; defaults to data/knowledge_base/SOURCE_QUALITY_CATALOG.json when present')
    args=parser.parse_args()
    if args.db:db=Path(args.db).expanduser().resolve()
    elif args.library=='radar_verified':
        active=Path(resolve_data_path('data/knowledge_base/ACTIVE_FEED.json'))
        profile=json.loads(active.read_text(encoding='utf-8'))
        db=(active.parent/profile['index_relative_path']).resolve()
    else:
        import re
        if not re.fullmatch(r'[A-Za-z0-9_-]+',args.library):parser.error('Invalid library name')
        db=Path(resolve_data_path('data/indexes'))/(args.library+'.fts5.db')
    options={}
    catalog = Path(args.quality_catalog).expanduser() if args.quality_catalog else Path(resolve_data_path('data/knowledge_base/SOURCE_QUALITY_CATALOG.json'))
    if args.quality_catalog or catalog.is_file():
        options['quality_catalog'] = catalog
    if args.semantic:
        vector_path=db.with_name(db.name.removesuffix('.fts5.db')+'.faiss')
        if not vector_path.is_file():parser.error('This library has no vector index; omit --semantic')
        if not args.forge_root:parser.error('--semantic requires --forge-root or JCODER_FORGE_ROOT')
        forge=Path(args.forge_root).resolve()
        if not (forge/'src/embed/embedder.py').is_file():parser.error('CorpusForge encoder source not found')
        # Reuse the installed producer encoder; never fetch a model or use GPU.
        os.environ.update({'CUDA_VISIBLE_DEVICES':'-1','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1',
                           'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2'})
        import socket
        def offline(*a,**kw):raise ConnectionRefusedError('Reference lookup is offline')
        socket.create_connection=offline;socket.socket.connect=offline
        import torch
        torch.set_num_threads(2);torch.set_num_interop_threads(1)
        def no_cuda(*a,**kw):raise RuntimeError('GPU allocation disabled for reference lookup')
        torch.cuda._lazy_init=no_cuda
        import sqlite3
        from core.doc_index import read_info
        con=sqlite3.connect(db.as_uri()+'?mode=ro',uri=True)
        try:info=read_info(con)
        finally:con.close()
        sys.path.insert(0,str(forge))
        from src.embed.embedder import Embedder
        with contextlib.redirect_stdout(sys.stderr):
            encoder=Embedder(model_name=info['embed_model'],device='cpu',backend='torch',dtype='float32',batch_size=2)
            if encoder._mode!='torch-cpu' or str(encoder._model.device)!='cpu':
                raise RuntimeError('The reference encoder did not stay on CPU')
            options.update(query_vector=encoder.embed_query(args.query),embedding_model=encoder.model_name)
    found=search_references(db,args.query,limit=args.top,max_chars=args.max_chars,**options)
    found['embedding_model_called']=args.semantic
    found['language_model_called']=False
    found['network_enabled']=False
    print(json.dumps(found,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
