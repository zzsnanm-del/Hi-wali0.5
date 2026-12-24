"""Check only the source subset. Full simulation still needs the external package."""
import hashlib
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parent


def load(name):
    return json.loads((ROOT / name).read_text(encoding='utf-8'))


class RoomArchive(unittest.TestCase):
    def test_hashes(self):
        hashes = load('checksums.json')['sha256']
        files = ['manifest.json', 'launch.sh', 'requirements-runtime.txt']
        files += [p.relative_to(ROOT).as_posix() for folder in ['scripts','config']
                  for p in (ROOT / folder).glob('*') if p.is_file() and p.suffix in {'.py','.json'}]
        self.assertEqual(len(files), 21)
        for name in files:
            with self.subTest(file=name):
                data = (ROOT / name).read_bytes().replace(b'\r\n', b'\n')
                self.assertEqual(hashlib.sha256(data).hexdigest(), hashes[name])

    def test_manifest(self):
        files = load('manifest.json')['files']
        self.assertEqual(files['entrypoint'], 'scene.usdc')
        for key, path in files.items():
            if key != 'entrypoint':
                self.assertTrue((ROOT / path).is_file(), path)
        doors = load(files['doors'])
        self.assertEqual((len(doors['openings']), len(doors['leaves'])), (2, 3))
        state = load(files['initial_state'])['objects']
        self.assertEqual(len({obj['id'] for obj in state}), len(state))
        for obj in state:
            self.assertAlmostEqual(sum(v*v for v in obj['orientation_wxyz']), 1., places=5)


if __name__ == '__main__':
    unittest.main()
