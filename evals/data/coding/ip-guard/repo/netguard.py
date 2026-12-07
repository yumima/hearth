
import ipaddress

BLOCKED = [ipaddress.ip_network(n) for n in (
    "0.0.0.0/8", "10.0.0.0/8", "127.0.0.0/8", "169.254.0.0/16", "172.16.0.0/12", "192.168.0.0/16",
    "224.0.0.0/4", "::1/128", "::/128", "fc00::/7", "fe80::/10", "ff00::/8")]

def is_blocked(addr: str) -> bool:
    """True for an address a fetch must not reach (in a BLOCKED network)."""
    ip = ipaddress.ip_address(addr)
    return any(ip in net for net in BLOCKED)
