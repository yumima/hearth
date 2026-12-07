fit() in history.py drops system messages when it trims a long chat. It must keep every system message (first, in their order) and still keep the newest turns that fit. Fix it.
