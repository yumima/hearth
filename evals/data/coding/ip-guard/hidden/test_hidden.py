
from netguard import is_blocked
def test_public(): assert not is_blocked("93.184.216.34") and not is_blocked("2606:4700::1111")
def test_private(): assert is_blocked("10.0.0.1") and is_blocked("127.0.0.1") and is_blocked("::1")
def test_mapped(): assert is_blocked("::ffff:127.0.0.1") and is_blocked("::ffff:192.168.1.1")
def test_mapped_public(): assert not is_blocked("::ffff:93.184.216.34")
