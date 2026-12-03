"""Check the exact code-only release file set and syntax."""
from pathlib import Path
import hashlib, ast
p=Path(__file__).resolve().parent
allowed=set(['.gitignore', 'INPUT_SCHEMA.md', 'PRP_nested_LODO/run_nested_lodo.py', 'README.md', 'check_release.py', 'lock_resampling.py', 'make_figures.py', 'make_remaining_figures.py', 'prepare_tables.py', 'prp_xread.py', 'requirements.txt', 'run_all.py', 'verify_core.py', 'verify_extended.py', 'verify_remaining.py'])
files={x.relative_to(p).as_posix() for x in p.rglob('*') if x.is_file() or x.is_symlink()}
assert files==allowed,(sorted(files-allowed),sorted(allowed-files))
for n in sorted(files):
    f=p/n; assert not f.is_symlink(); b=f.read_bytes(); b.decode('utf-8')
    if f.suffix=='.py': ast.parse(b,filename=n)
    print(hashlib.sha256(b).hexdigest(),n)
print('PASS: exact code-only file allowlist and syntax.')
