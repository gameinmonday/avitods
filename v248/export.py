"""Issue the V248 submission from the previous V240 vector."""
from v248.decision import choice, predict
from v247.release import export

if __name__ == '__main__':
    export(choice(), predict)
