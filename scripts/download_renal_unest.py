"""Download the official renal UNEST bundle with pinned revision and SHA256 verification."""
import hashlib
import json
import subprocess
from pathlib import Path

REPOSITORY = 'MONAI/renalStructures_UNEST_segmentation'
FILES = ['LICENSE','configs/metadata.json','configs/inference.json','docs/README.md',
         'scripts/__init__.py','scripts/networks/__init__.py','scripts/networks/unest.py',
         'scripts/networks/unest_block.py','scripts/networks/patchEmbed3D.py',
         'scripts/networks/nest_transformer_3D.py','scripts/networks/nest/__init__.py',
         'scripts/networks/nest/utils.py','models/model.pt']
EXPECTED_WEIGHTS_SHA256 = '8928e88771d31945c51d1b302a8448825e6f9861a543a6e1023acb9576840962'

def digest(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()

def fetch(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.download')
    subprocess.run(['curl','-fL','--retry','3','--max-time','900',url,'-o',str(temporary)],check=True)
    temporary.replace(path)

def download(root: Path = Path('pretrained/renal_unest')) -> None:
    root.mkdir(parents=True,exist_ok=True)
    info_path=root/'hub_model_info.json'
    if not info_path.exists():
        fetch(f'https://huggingface.co/api/models/{REPOSITORY}',info_path)
    revision=json.loads(info_path.read_text())['sha']
    hashes={}
    for name in FILES:
        path=root/name
        if not path.exists():
            print('Downloading',name,flush=True)
            fetch(f'https://huggingface.co/{REPOSITORY}/resolve/{revision}/{name}',path)
        hashes[name]=digest(path)
    if hashes['models/model.pt'] != EXPECTED_WEIGHTS_SHA256:
        raise ValueError('Downloaded checkpoint SHA256 differs from the official LFS object')
    (root/'provenance.json').write_text(json.dumps({'repository':REPOSITORY,'revision':revision,
          'file_sha256':hashes,'weights_sha256_verified':True},indent=2)+'\n')
    print('Verified checkpoint at',root/'models/model.pt',flush=True)

if __name__=='__main__':
    download()
