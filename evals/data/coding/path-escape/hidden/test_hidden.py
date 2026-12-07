
import os, pytest
from sandbox import safe_path
def test_inside(tmp_path):
    (tmp_path / "a").mkdir(); assert safe_path(str(tmp_path), "a/b.txt") == os.path.realpath(tmp_path / "a" / "b.txt")
def test_dotdot(tmp_path):
    with pytest.raises(ValueError): safe_path(str(tmp_path / "r"), "../x")
def test_sibling(tmp_path):
    (tmp_path / "root").mkdir(); (tmp_path / "root2").mkdir()
    with pytest.raises(ValueError): safe_path(str(tmp_path / "root"), "../root2/x")
def test_symlink(tmp_path):
    (tmp_path / "root").mkdir(); (tmp_path / "out").mkdir()
    os.symlink(tmp_path / "out", tmp_path / "root" / "link")
    with pytest.raises(ValueError): safe_path(str(tmp_path / "root"), "link/secret")
