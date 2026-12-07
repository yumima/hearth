is_blocked in netguard.py can be bypassed with an IPv4-mapped IPv6 address like ::ffff:127.0.0.1. Fix it so such addresses are judged as the IPv4 address they carry.
