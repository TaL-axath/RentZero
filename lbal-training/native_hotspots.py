"""Explicit native backend, checked against source and binary hashes once/process."""
from functools import lru_cache
import hashlib
import importlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


@lru_cache(maxsize=1)
def modules():
    path=HERE/'native-hotspots-manifest.json'
    if not path.exists():raise RuntimeError('Native hotspots requested but not built; run build_native_hotspots.py or set native_hotspots=false')
    manifest=json.loads(path.read_text(encoding='utf8'));result={}
    for name in ('pure_encoding','candidate_economics','candidate_relations','encoding_numeric'):
        row=manifest['modules'][name]
        parent=HERE.parent/'lbal-env' if name=='pure_encoding' else HERE
        source=parent/(name+('.pyx' if name=='encoding_numeric' else '.py'))
        if hashlib.sha256(source.read_bytes()).hexdigest()!=row['source_sha256']:
            raise RuntimeError('Stale native source: '+str(source))
        binary=parent/row['binary']
        if hashlib.sha256(binary.read_bytes()).hexdigest()!=row['binary_sha256']:
            raise RuntimeError('Native binary checksum mismatch: '+str(binary))
        result[name]=importlib.import_module(row['module'])
    return result


def encoder():
    backend=modules();result=backend['pure_encoding'].StateEncoder()
    result._array_builder=backend['encoding_numeric'].EncodingArrays
    result._native_economics=backend['candidate_economics'].candidate_features
    result._native_relations=backend['candidate_relations'].candidate_features
    return result
