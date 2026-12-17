#!/usr/bin/env python3
"""Complete reference records only. No cropping to meet the size requirement."""
from __future__ import annotations
import csv, gzip, hashlib, json, os, random, re, time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

MAX_BASES = 200_000_000  # exclusive, decimal MB for one byte/base
EUTILS = 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/'
UCSC = 'https://hgdownload.soe.ucsc.edu/goldenPath/sacCer3/'
# Single complete versioned reference records, not concatenated chromosomes or prefixes.
# name, human-readable label, accession, role

ALLOWED = frozenset(b'ACGTRYSWKMBDHVN')
MANIFEST_FIELDS = ['name','label','accession','role','original_bases','canonical_bases','removed_ambiguous','sha256','fasta_sha256','source','path']

def sha256(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()

def write_json(path,obj):
 path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n'); tmp.replace(path)

def write_tsv(path, rows, fields=None):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 rows=list(rows);fields=fields or list(rows[0])
 tmp=path.with_suffix(path.suffix+'.tmp')
 with tmp.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields,delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(rows)
 tmp.replace(path)

def request(url, attempts=5):
 for i in range(attempts):
  try:
   with urlopen(Request(url,headers={'User-Agent':'CODIX-paper/1.1'}),timeout=120) as r: body=r.read()
   time.sleep(0.36) # <= 3 requests/s, excluding request time
   return body
  except Exception as e:
   if i==attempts-1: raise RuntimeError(f'Download failed: {url}: {e}') from e
   print(f'Retrying download ({i+1}/{attempts}): {e}',flush=True);time.sleep(min(2**i,20))

def ncbi(endpoint, **params):
 params.update(tool='CODIX_paper')
 if os.environ.get('NCBI_EMAIL'): params['email']=os.environ['NCBI_EMAIL']
 if os.environ.get('NCBI_API_KEY'): params['api_key']=os.environ['NCBI_API_KEY']
 return EUTILS+endpoint+'?'+urlencode(params)

def parse_fasta(data, accession=None, expected_length=None):
 lines=data.splitlines();heads=[i for i,l in enumerate(lines) if l.startswith(b'>')]
 if not lines or heads!=[0]: raise ValueError('Expected exactly one FASTA record')
 header=lines[0][1:].decode('ascii','replace'); token=header.split()[0]
 if accession and not re.fullmatch(re.escape(accession)+r'(?::\d+-\d+)?',token):
  raise ValueError(f'FASTA accession mismatch: wanted {accession}, got {token}')
 seq=b''.join(l.strip() for l in lines[1:]).upper()
 if not seq or not set(seq)<=ALLOWED: raise ValueError('Invalid or empty DNA FASTA')
 if expected_length is not None and len(seq)!=expected_length: raise ValueError(f'FASTA length {len(seq)} != expected {expected_length}')
 return header,seq

def fetch_length(accession, get=request):
 obj=json.loads(get(ncbi('esummary.fcgi',db='nuccore',id=accession,retmode='json')))
 result=obj['result'];uids=result['uids']
 if len(uids)!=1: raise ValueError(f'Expected exactly one ESummary record for {accession}')
 doc=result[uids[0]]
 if doc['accessionversion']!=accession: raise ValueError(f'Unexpected accession version: {doc["accessionversion"]}')
 length=int(doc['slen'])
 if not 0<length<MAX_BASES: raise ValueError(f'Excluding {accession}: original length {length:,} not below {MAX_BASES:,}; never truncated')
 return length,doc.get('title',accession)

def download_record(root, record, get=request, chunk_size=4_000_000):
 name,label,acc,role=record; root=Path(root);root.mkdir(parents=True,exist_ok=True)
 raw=root/(name+'.fasta'); out=root/(name+'.seq'); meta=root/(name+'.json')
 if raw.is_file() and out.is_file() and meta.is_file():
  m=json.loads(meta.read_text())
  if m['accession']==acc and m['original_bases']<MAX_BASES and m['sha256']==sha256(out) and m['fasta_sha256']==sha256(raw):
   print(f'Cached {name}: {m["canonical_bases"]:,} bases',flush=True);return m
 length,title=fetch_length(acc,get)
 print(f'Downloading complete {acc} ({length:,} bases): {label}',flush=True)
 rawtmp=raw.with_suffix('.fasta.tmp');outtmp=out.with_suffix('.seq.tmp');n=0;canonical=0
 chunks=root/'.chunks'/acc;chunks.mkdir(parents=True,exist_ok=True)
 try:
  with rawtmp.open('wb') as f, outtmp.open('wb') as g:
   f.write(f'>{acc} {title}\n'.encode('utf-8'))
   # Requests partition the full reference record; ALL chunks are reassembled.
   # No prefix sampling, no trimming to the size threshold.
   for start in range(1,length+1,chunk_size):
    end=min(length,start+chunk_size-1)
    part=chunks/f'{start}-{end}.fasta'
    try:
     _,seq=parse_fasta(part.read_bytes(),acc,end-start+1)
    except (OSError,ValueError):
     body=get(ncbi('efetch.fcgi',db='nuccore',id=acc,rettype='fasta',retmode='text',seq_start=start,seq_stop=end,strand=1))
     _,seq=parse_fasta(body,acc,end-start+1)
     tmp=part.with_suffix('.tmp');tmp.write_bytes(body);tmp.replace(part)
    n+=len(seq);clean=seq.translate(None,b'RYSWKMBDHVN');canonical+=len(clean)
    for i in range(0,len(seq),80):f.write(seq[i:i+80]+b'\n')
    g.write(clean)
  if n!=length or not canonical:raise ValueError(f'Invalid assembled record {acc}: {n}/{length}, canonical={canonical}')
  rawtmp.replace(raw);outtmp.replace(out)
 finally:
  rawtmp.unlink(missing_ok=True);outtmp.unlink(missing_ok=True)
 m=dict(name=name,label=label,accession=acc,role=role,original_bases=n,canonical_bases=canonical,removed_ambiguous=n-canonical,sha256=sha256(out),fasta_sha256=sha256(raw),source='NCBI nuccore',path=str(out.resolve()))
 write_json(meta,m)
 import shutil
 shutil.rmtree(chunks)
 return m

def real_annotations(root, records, get=request):
 """Use sacCer3 chrIV only after proving reference equality and coordinate identity."""
 root=Path(root);out=root/'Yeast_chrIV.repeats.tsv';proof=root/'Yeast_chrIV.annotation.json'
 m=next(r for r in records if r['name']=='Yeast_chrIV')
 if m['removed_ambiguous']!=0:raise ValueError('Annotated chrIV must have no removed symbols: original coordinates required')
 if out.exists() and proof.exists():
  info=json.loads(proof.read_text())
  if info['sequence_sha256']==m['sha256'] and info['annotation_sha256']==sha256(out):return out
 _,ucsc=parse_fasta(gzip.decompress(get(UCSC+'chromosomes/chrIV.fa.gz')))
 if hashlib.sha256(ucsc).hexdigest()!=m['sha256']:raise ValueError('UCSC sacCer3 chrIV differs from NCBI reference; refusing mismatched annotations')
 rows=[]
 for line in gzip.decompress(get(UCSC+'database/simpleRepeat.txt.gz')).decode().splitlines():
  fields=line.split('\t')
  if len(fields)<6: raise ValueError('Invalid UCSC simpleRepeat row')
  if fields[1]!='chrIV':continue
  start,end,period=int(fields[2]),int(fields[3]),int(fields[5])
  if not 0<=start<end<=m['original_bases']:raise ValueError('Annotation coordinates out of bounds')
  rows.append(dict(start=start,end=end,period=period,source='UCSC sacCer3 simpleRepeat'))
 if not rows:raise ValueError('No chrIV simpleRepeat annotations')
 write_tsv(out,rows)
 write_json(proof,dict(sequence_sha256=m['sha256'],annotation_sha256=sha256(out),reference_url=UCSC+'chromosomes/chrIV.fa.gz',annotation_url=UCSC+'database/simpleRepeat.txt.gz',count=len(rows)))
 return out

