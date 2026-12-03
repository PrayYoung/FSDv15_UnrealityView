"""The cache-only orbit must not import native-teacher dependencies."""
import subprocess,sys
from pathlib import Path


def test_depth_loader_import_is_independent_of_native_teacher():
    root=Path(__file__).resolve().parents[1]
    probe='''
import sys,importlib.abc
class BlockNative(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname in ('prepare_chase_teacher','tools.chase_3dgs.diagnostic_common','tools.chase_3dgs.native_scene'):
            raise ImportError('Native teacher is unavailable in cache-only staging')
sys.meta_path.insert(0,BlockNative())
from tools.chase_3dgs.explicit_proof import load_depth
assert callable(load_depth)
'''
    subprocess.run([sys.executable,'-c',probe],cwd=root,check=True)
