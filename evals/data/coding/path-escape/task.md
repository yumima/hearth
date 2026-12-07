safe_path in sandbox.py is meant to refuse any path outside root, but a symlink inside root that points outside gets through, and so does a sibling folder whose name starts with root's. Fix it.
