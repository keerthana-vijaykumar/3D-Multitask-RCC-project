"""Config files: the default loads, and no two configs are silent duplicates."""
import hashlib,unittest
from pathlib import Path
from src.config import load_config

class ConfigTests(unittest.TestCase):
    def test_default_config_loads(self):
        self.assertIsInstance(load_config(),dict)
    def test_no_duplicate_config_files(self):
        digests={}
        for path in sorted(Path('configs').glob('*.yaml')):
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertNotIn(digest,digests,f'{path} duplicates {digests.get(digest)}')
            digests[digest]=path

if __name__=='__main__':unittest.main()
