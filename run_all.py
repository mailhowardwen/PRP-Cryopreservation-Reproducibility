"""Reproduce the reported numerical analyses using only the journal supplementary workbook."""
from pathlib import Path
import argparse, hashlib, json, os, shutil, subprocess, sys, tempfile
sys.dont_write_bytecode = True
from prepare_tables import prepare
WORKBOOK_SHA256 = "fc1e9b394889bb8181897cf46ee56ea189369c65c09f3f229b986821d7944428"
SCRIPTS = ['PRP_nested_LODO/run_nested_lodo.py','verify_core.py','verify_extended.py','verify_remaining.py','lock_resampling.py','make_figures.py','make_remaining_figures.py']
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--supplement', type=Path, required=True, help='Journal supplementary numerical workbook (XLSX)')
    ap.add_argument('--output', type=Path, required=True, help='New local output directory outside this code directory')
    ap.add_argument('--skip-figures', action='store_true', help='Run numerical analyses without rendering plots')
    a=ap.parse_args(); root=Path(__file__).resolve().parent; workbook=a.supplement.resolve(); out=a.output.resolve()
    if not workbook.is_file() or workbook.suffix.lower()!='.xlsx': ap.error('A supplementary XLSX file is required.')
    if out.exists() or root==out or root in out.parents: ap.error('Choose a new output directory outside the code directory.')
    workbook_bytes=workbook.read_bytes()
    digest=hashlib.sha256(workbook_bytes).hexdigest()
    if digest!=WORKBOOK_SHA256: ap.error('Workbook SHA-256 does not match the designated supplementary release. No analyses were run.')
    # Do not propagate credentials, connector configuration, or proxy settings.
    env={k:os.environ[k] for k in ('PATH','SYSTEMROOT','WINDIR','LANG','LC_ALL','LC_CTYPE') if k in os.environ}
    env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1')
    with tempfile.TemporaryDirectory(prefix='prp-reproduction-') as tmp:
        p=Path(tmp)
        for name in SCRIPTS:
            target=p/name; target.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(root/name,target)
        env['MPLCONFIGDIR']=str(p/'matplotlib_config')
        staged_workbook=p/'published_supplement.xlsx'; staged_workbook.write_bytes(workbook_bytes)
        prepare(staged_workbook,p)
        def run(name,*args):
            print(name,flush=True); subprocess.run([sys.executable,str(p/name),*map(str,args)],cwd=p,env=env,check=True)
        for name in SCRIPTS[:4]: run(name)
        run('lock_resampling.py',p,p/'locked_tables')
        if not a.skip_figures:
            for name in SCRIPTS[5:]: run(name)
        out.mkdir(parents=True,exist_ok=False)
        for name in ['audit_outputs','locked_tables','audit_figures']:
            if (p/name).is_dir(): shutil.copytree(p/name,out/name)
        model_out=out/'model_results'; model_out.mkdir()
        for f in (p/'PRP_nested_LODO').glob('*.csv'):
            if f.name not in ('baseline.csv','longitudinal.csv'): shutil.copyfile(f,model_out/f.name)
        if (p/'PRP_nested_LODO/summary.json').is_file(): shutil.copyfile(p/'PRP_nested_LODO/summary.json',model_out/'summary.json')
        (out/'input_provenance.json').write_text(json.dumps({'source':'journal supplementary numerical workbook','sha256':digest},indent=2)+'\n')
    print('Reproduction complete. Inspect audit_outputs/verification.csv for numerical tolerance exceptions.')
if __name__=='__main__': main()
