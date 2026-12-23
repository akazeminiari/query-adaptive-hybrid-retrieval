#!/usr/bin/env python3
"""Generate and verify SHA-256 for final GitHub release candidates.

Run inside a clean working tree after checking the provenance of the nine analysis/scripts
files against the versions originally used for generating the experiment outputs.
"""
from pathlib import Path
import hashlib,sys
ROOT=Path(__file__).resolve().parent
TARGET=ROOT/'CHECKSUMS_SHA256.txt'
EXCLUDES={'CHECKSUMS_SHA256.txt','DATA_AVAILABILITY_AFTER_PUBLICATION.txt','PUBLISHING_CHECKLIST.md'}
FILES=[]
for p in ROOT.rglob('*'):
 if not p.is_file(): continue
 rel=p.relative_to(ROOT).as_posix()
 if rel.startswith('.git/') or rel.startswith('__pycache__/') or rel.startswith('qa_') or rel.endswith(('.pyc','.docx','.zip')):continue
 if rel in EXCLUDES or rel=='regenerate_checksums.py':continue
 if rel.startswith('analysis/') or rel in {'README_REPRODUCIBILITY_v1.1.0.md','README.md','CITATION.cff','VERIFICATION.md','MANIFEST.json','verify_release.py'}:
  FILES.append(p)
FILES.sort(key=lambda x:x.relative_to(ROOT).as_posix())
lines=[]
for p in FILES:
 h=hashlib.sha256(p.read_bytes()).hexdigest();lines.append(f'{h}  {p.relative_to(ROOT).as_posix()}')
if '--write' in sys.argv:
 TARGET.write_text('\n'.join(lines)+'\n',encoding='utf-8')
 print('WROTE',len(lines),'hashes to',TARGET)
else:
 if not TARGET.exists():sys.exit('No checksum file; run with --write')
 known={row.split('  ',1)[1]:row.split('  ',1)[0] for row in TARGET.read_text().splitlines() if '  ' in row}
 misses=[]
 for row in lines:
  h,f=row.split('  ',1)
  if known.get(f)!=h:misses.append(f)
 if misses:sys.exit('MISMATCH: '+'; '.join(misses[:20]))
 print('PASS:',len(lines),'files match hashes')
