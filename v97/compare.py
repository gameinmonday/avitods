from v95.compare import ROWS,tabulate
ADDED=ROWS+[
 (97,'committee/majority','Большинство трёх групп DeepSets'),
 (97,'committee/paired','Большинство с парной поправкой к цене'),
 (97,'committee/mean','Один голос по среднему шести ансамблей DeepSets')]
if __name__=='__main__':tabulate(ADDED,97)
