"""Package V240 from V225 scores and original historical rows."""
from v240.decision import choice, check
from v240.predict import test
from v247.release import export

if __name__ == '__main__':
    export(choice(), test, check)
