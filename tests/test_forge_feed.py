"""Validate producer/consumer identity, row alignment and read-only retrieval."""
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np
import pytest

from core.reference_search import search_references
from ingestion.forge_feed import inspect_export, import_export, sha256


def make_export(root, *, zero=False):
    root.mkdir()
    rows = [
        {"chunk_id":"a1", "source_doc_hash":"a"*64,"source_path":"A.pdf","text":"Hann window tap weights reduce spectral leakage.","page_start":3,"page_end":3},
        {"chunk_id":"b1", "source_doc_hash":"b"*64,"source_path":"B.pdf","text":"Sampling clock timing jitter affects digital conversion."},
        {"chunk_id":"a2", "source_doc_hash":"a"*64,"source_path":"A.pdf","text":"Matched filters compress a linear frequency modulation chirp.","page_start":4,"page_end":4},
    ]
    (root/'chunks.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    # A/B/A order deliberately differs from the document-grouped database.
    vectors = np.array([[1,0],[-1,0],[0,1]],dtype=np.float16)
    if zero:vectors[:]=0
    np.save(root/'vectors.npy',vectors)
    (root/'entities.jsonl').write_text('')
    (root/'manifest.json').write_text(json.dumps({'chunk_count':3,'vector_dim':2,'embedding_model':'fixture/model'}))
    reseal(root)
    return root


def reseal(root):
    names=('chunks.jsonl','vectors.npy','entities.jsonl','manifest.json')
    (root/'READY.json').write_text(json.dumps({'version':1,'scope':'core_artifacts_only','sha256':{n:sha256(root/n) for n in names}}))


def test_hybrid_import_keeps_vector_rows_with_their_original_chunks(tmp_path):
    pytest.importorskip('faiss')
    source=make_export(tmp_path/'export')
    result=import_export(source,tmp_path/'indexes','radar')
    db=tmp_path/'indexes'/(result['library']+'.fts5.db')
    before=sha256(db)
    keyword=search_references(db,'Hann leakage',limit=2,max_chars=500)
    assert keyword['hits'][0]['chunk_id']=='a1'
    assert keyword['hits'][0]['source_sha256']=='a'*64
    assert keyword['hits'][0]['page_start']==3
    semantic=search_references(db,'unrelatedphrase',query_vector=[0,1],embedding_model='fixture/model',limit=1)
    assert semantic['hits'][0]['chunk_id']=='a2'
    assert semantic['hits'][0]['matched_by']==['vector']
    assert sha256(db)==before
    assert not keyword['language_model_called'] and not keyword['embedding_model_called']
    assert import_export(source,tmp_path/'indexes','radar')['already_published']


def test_unsealed_or_tampered_export_is_rejected(tmp_path):
    source=make_export(tmp_path/'export')
    (source/'chunks.jsonl').write_text((source/'chunks.jsonl').read_text()+'\n')
    with pytest.raises(ValueError,match='hash mismatch'):inspect_export(source)
    (source/'READY.json').unlink()
    with pytest.raises(ValueError,match='Missing'):inspect_export(source)


def test_semantic_import_refuses_zero_vectors_but_keyword_mode_is_explicit(tmp_path):
    source=make_export(tmp_path/'export',zero=True)
    with pytest.raises(ValueError,match='Zero vectors'):import_export(source,tmp_path/'indexes','radar')
    result=import_export(source,tmp_path/'indexes','radar',keyword_only=True)
    assert result['keyword_only']
    assert not (tmp_path/'indexes'/(result['library']+'.faiss')).exists()


def test_vector_query_requires_same_model_even_when_dimensions_match(tmp_path):
    pytest.importorskip('faiss')
    result=import_export(make_export(tmp_path/'export'),tmp_path/'indexes','radar')
    db=tmp_path/'indexes'/(result['library']+'.fts5.db')
    with pytest.raises(ValueError,match='must match'):search_references(db,'Hann',query_vector=[1,0],embedding_model='another/model')


def test_character_budget_and_paths_cannot_escape(tmp_path):
    result=import_export(make_export(tmp_path/'export',zero=True),tmp_path/'indexes','radar',keyword_only=True)
    db=tmp_path/'indexes'/(result['library']+'.fts5.db')
    found=search_references(db,'Hann OR jitter "',max_chars=128)
    assert sum(len(x['text']) for x in found['hits'])<=128
    with pytest.raises(ValueError):import_export(tmp_path/'export',tmp_path/'indexes','../oops')


def test_manifest_count_mismatch_cannot_be_published(tmp_path):
    source=make_export(tmp_path/'export')
    manifest=json.loads((source/'manifest.json').read_text());manifest['chunk_count']=4
    (source/'manifest.json').write_text(json.dumps(manifest));reseal(source)
    with pytest.raises(ValueError,match='counts/dimensions'):import_export(source,tmp_path/'indexes','radar')
    assert not list((tmp_path/'indexes').glob('*.fts5.db'))


def test_existing_index_corruption_is_not_silently_accepted(tmp_path):
    source=make_export(tmp_path/'export',zero=True)
    result=import_export(source,tmp_path/'indexes','radar',keyword_only=True)
    db=tmp_path/'indexes'/(result['library']+'.fts5.db')
    db.write_bytes(db.read_bytes()+b'altered')
    with pytest.raises(ValueError,match='hash check'):import_export(source,tmp_path/'indexes','radar',keyword_only=True)


def test_failure_before_database_visibility_can_be_retried(tmp_path, monkeypatch):
    import ingestion.forge_feed as feed
    source=make_export(tmp_path/'export',zero=True)
    destination=tmp_path/'indexes'
    real_replace=feed.os.replace
    def interrupted(src,dst):
        if str(dst).endswith('.fts5.db'):
            raise OSError('simulated interruption at database publication')
        return real_replace(src,dst)
    monkeypatch.setattr(feed.os,'replace',interrupted)
    with pytest.raises(OSError,match='simulated interruption'):
        import_export(source,destination,'radar',keyword_only=True)
    assert not list(destination.glob('*.fts5.db'))
    assert not list(destination.glob('*.publish.lock'))
    monkeypatch.setattr(feed.os,'replace',real_replace)
    result=import_export(source,destination,'radar',keyword_only=True)
    db=destination/(result['library']+'.fts5.db')
    assert search_references(db,'Hann')['hits'][0]['chunk_id']=='a1'


def test_busy_publisher_is_not_overwritten(tmp_path):
    source=make_export(tmp_path/'export',zero=True)
    report=inspect_export(source)
    destination=tmp_path/'indexes';destination.mkdir()
    name='radar__'+report['source_fingerprint'][:16]+'_sparse'
    lock=destination/('.'+name+'.publish.lock')
    lock.write_text('another publisher')
    with pytest.raises(RuntimeError,match='Another import'):
        import_export(source,destination,'radar',keyword_only=True)
    assert lock.read_text()=='another publisher'
    assert not list(destination.glob('*.fts5.db'))


def test_lookup_cli_is_json_and_works_outside_checkout(tmp_path):
    import os,subprocess,sys
    source=make_export(tmp_path/'export',zero=True)
    result=import_export(source,tmp_path/'indexes','radar',keyword_only=True)
    db=tmp_path/'indexes'/(result['library']+'.fts5.db')
    script=Path(__file__).resolve().parents[1]/'tools/reference_lookup.py'
    run=subprocess.run([sys.executable,str(script),'Hann','--db',str(db)],cwd=tmp_path,
        capture_output=True,text=True,check=True,env={**os.environ,'PYTHONIOENCODING':'utf-8'})
    found=json.loads(run.stdout)
    assert found['hits'][0]['chunk_id']=='a1'
    assert found['language_model_called'] is False
    assert found['embedding_model_called'] is False
    assert found['network_enabled'] is False
    bad=subprocess.run([sys.executable,str(script),'Hann','--db',str(db),'--semantic'],
        cwd=tmp_path,capture_output=True,text=True)
    assert bad.returncode!=0 and 'no vector index' in bad.stderr


def test_explicit_chunk_only_feed_can_be_imported_for_keyword_search(tmp_path):
    source=make_export(tmp_path/'export')
    np.save(source/'vectors.npy',np.empty((0,2),dtype=np.float16))
    manifest=json.loads((source/'manifest.json').read_text())
    manifest.update(embedding_status='not_requested',vector_count=0)
    (source/'manifest.json').write_text(json.dumps(manifest));reseal(source)
    inspected=inspect_export(source)
    assert inspected['chunks']==3 and inspected['vector_rows']==0 and inspected['chunk_only']
    with pytest.raises(ValueError,match='chunk-only export requires'):
        import_export(source,tmp_path/'indexes','radar')
    result=import_export(source,tmp_path/'indexes','radar',keyword_only=True)
    db=tmp_path/'indexes'/(result['library']+'.fts5.db')
    assert search_references(db,'Hann')['hits'][0]['chunk_id']=='a1'
    manifest.pop('embedding_status')
    (source/'manifest.json').write_text(json.dumps(manifest));reseal(source)
    with pytest.raises(ValueError,match='counts/dimensions'):
        inspect_export(source)
