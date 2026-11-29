"""H2-only edit to the official loader (dataset.py, commit 980a5b7): accept session folders named h2.YYYY.MM.DD.

The loader finds the session name in a file path by its t15./t12. prefix; H2 sessions use the prefix h2. so they are
never mistaken for another participant. No other behaviour changes.
"""
OLD = "(s.startswith('t15.20') or s.startswith('t12.20'))"
NEW = "(s.startswith('t15.20') or s.startswith('t12.20') or s.startswith('h2.20'))"


def patch(path):
    s = open(path).read()
    assert s.count(OLD) == 1, 'unexpected dataset.py'
    open(path, 'w').write(s.replace(OLD, NEW))
