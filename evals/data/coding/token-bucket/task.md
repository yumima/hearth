The rate limiter in ratelimit.py refills far too slowly after a pause (and allow() can go negative). Fix the refill so tokens accrue at `rate` per second up to `capacity`.
