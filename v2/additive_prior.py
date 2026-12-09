"""Regularized additive query-softmax prior, fitted only on labeled training queries."""
import numpy as np


class AdditivePrior:
    """A small histogram GAM. Pairwise terms let effects vary with query context."""
    main = [
        'pctr_z', 'pctr_pct', 'pctr_fraction_best', 'pctr', 'price_z', 'price_pct',
        'item_age_days_pct', 'abs_price_vs_user_logcat_median', 'price_vs_user_logcat_median_7d',
        'user_item_views_7d', 'user_item_hours_since_view',
        'txt_idf_prefix_query_coverage_pct', 'txt_trigram_jaccard_pct',
        'txt_trigram_title_precision_pct', 'txt_idf_prefix_query_coverage',
        'txt_trigram_title_precision', 'ctx_peer_term_pctr', 'ctx_best_other_title_jaccard',
        'title_past_gain', 'item_past_gain', 'txt_title_words', 'txt_number_coverage',
    ]
    interactions = [
        ('category','pctr_pct'), ('location_id','pctr_pct'), ('pctr_group_std','pctr_pct'),
        ('pctr_group_median','pctr_pct'), ('category','price_pct'), ('category','price_z'),
        ('location_id','price_pct'), ('category','item_age_days_pct'),
        ('category','txt_trigram_jaccard_pct'), ('category','txt_idf_prefix_query_coverage_pct'),
        ('txt_query_words','txt_idf_prefix_query_coverage_pct'),
        ('txt_query_words','txt_trigram_title_precision_pct'),
        ('pctr_pct','txt_idf_prefix_query_coverage_pct'), ('pctr_pct','user_item_views_7d'),
        ('category','abs_price_vs_user_logcat_median'),
    ]

    def __init__(self, names):
        self.names = list(names)
        self.specs = {}
        self.weights = {}

    def _fit_spec(self, values, name):
        if name in ('location_id','category','txt_query_words'):
            ids, counts = np.unique(values[np.isfinite(values)],return_counts=True)
            keep = counts >= (1200 if name == 'location_id' else 150)
            return True, ids[keep]
        q = np.arange(1,12)/12
        if name in ('pctr_pct','pctr_z','price_pct','item_age_days_pct'):
            q = np.arange(1,20)/20
        return False, np.unique(np.nanquantile(values[np.isfinite(values)],q)) if np.isfinite(values).any() else np.array([])

    def _encode(self,x):
        bins = {}
        for name,(categorical,cut) in self.specs.items():
            col = x[:,self.names.index(name)]
            idx = np.searchsorted(cut,col,side='left')
            if categorical:
                valid = (idx < len(cut)) & np.isfinite(col)
                if len(cut):
                    valid &= cut[np.minimum(idx,len(cut)-1)] == col
                idx = np.where(valid,idx+1,0)
            else:
                idx = np.where(np.isfinite(col),idx+1,0)
            bins[name] = idx.astype('int32')
        return bins

    def _term(self, key, bins):
        if isinstance(key, tuple):
            a,b = key
            size = len(self.specs[b][1]) + 2
            n = (len(self.specs[a][1])+2) * size
            return bins[a]*size + bins[b], n
        return bins[key],len(self.specs[key][1])+2

    def fit(self, x, gain, groups, initial):
        starts = np.r_[0,groups.cumsum()[:-1]]
        counts = np.repeat(np.add.reduceat(gain, starts),groups)
        extra = [c for c in self.names if c.startswith('pretrained') or c.startswith('navec')]
        # Pretrained cosine, coverage and score features add smooth lexical effects.
        main = [c for c in self.main + extra if c in self.names]
        pair = [p for p in self.interactions if p[0] in self.names and p[1] in self.names]
        terms = list(dict.fromkeys(main + pair))
        cols = list(dict.fromkeys(main + [c for p in pair for c in p]))
        for c in cols:
            self.specs[c] = self._fit_spec(x[:,self.names.index(c)],c)
        bins = self._encode(x)
        coded = {key:self._term(key,bins) for key in terms}
        self.weights = {key:np.zeros(n) for key,(_,n) in coded.items()}
        scores = initial.copy()
        for _ in range(3):
            for key, (codes,n) in coded.items():
                maxima = np.maximum.reduceat(scores,starts)
                exp = np.exp(scores - np.repeat(maxima,groups))
                p = exp / np.repeat(np.add.reduceat(exp,starts),groups)
                pred = counts*p
                grad = np.bincount(codes,weights=gain-pred,minlength=n)
                hess = np.bincount(codes,weights=pred*(1-p),minlength=n)
                # Gaussian shrinkage stabilizes terms with few observed actions.
                ridge = 32 if isinstance(key,tuple) else 12
                if isinstance(key,tuple) and key[0]=='location_id':
                    ridge = 50
                delta = .55*(grad-ridge*self.weights[key])/(hess+ridge)
                delta = np.clip(delta,-.8,.8)
                self.weights[key] += delta
                scores += delta[codes]
        return scores

    def predict(self, x, initial):
        bins = self._encode(x)
        pred = initial.copy()
        for key,weights in self.weights.items():
            idx,_ = self._term(key,bins)
            pred += weights[idx]
        return pred
