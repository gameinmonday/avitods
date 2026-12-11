"""Insert round 22 in the complete historical table."""
from v21.compare import ROWS,create,ROOT
EXTRA=[(22,'auction/bulk_after','V21 с поправкой на массовую публикацию'),
       (22,'auction/return_after','V21 с поправкой на повторные открытия'),
       (22,'auction/supply','V21 с двумя поправками к предложению'),
       (22,'auction/corroborated','Сильный штраф за подтверждённую серию публикаций'),
       (22,'neural/report','Сеть с 129 параметрами для недавних повторов'),
       (22,'semantic/report','Поправка по уточнению запроса'),
       (23,'contrast/contrast','Парный выбор среди первых 16'),
       (24,'transport/tilted','Взвешенный парный выбор'),
       (24,'transport/robust','Сглаженный парный выбор'),
       (25,'micro/micro','V22 и сеть с 129 параметрами'),
       (26,'combo/full','V25 и вся парная поправка V24'),
       (26,'combo/half','V25 и половина парной поправки V24')]
def run(extra=EXTRA):
    create(ROWS+extra)
    src=ROOT/'results_v21/comparison.csv'
    dest=ROOT/'results_v22/comparison.csv'
    dest.parent.mkdir(parents=True,exist_ok=True)
    src.replace(dest)
    create()
if __name__=='__main__':run()
