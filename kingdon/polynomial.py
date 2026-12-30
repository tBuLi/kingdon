""" Polynomials and rational polynomials, which :code:`kingdon` uses in place of :mod:`sympy` for fast symbolic code generation. """
import itertools
import math
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping
from fractions import Fraction
from numbers import Number

import sympy
from sympy import Mul, Add, Symbol

from kingdon.reductions import power_supply, tree_sum


# ---------------------------------------------------------------------------
# Polynomial CSE helpers (ported from polynomial.js)
# ---------------------------------------------------------------------------



def poly_format(poly_args):
    """Format a raw polynomial args list (or 0) to a Python code string."""
    if poly_args == 0 or poly_args == []:
        return '0'
    terms = []
    for monomial in poly_args:
        coeff = monomial[0]
        factors = monomial[1:]
        if not factors:
            terms.append(str(coeff))
        else:
            parts = []
            for f in factors:
                if isinstance(f, list):
                    inner = poly_format(f)
                    parts.append(f'({inner})')
                elif f != 1:
                    parts.append(str(f))
            if coeff == 1:
                terms.append('*'.join(parts) if parts else '1')
            elif coeff == -1:
                terms.append('-' + '*'.join(parts) if parts else '-1')
            else:
                terms.append('*'.join([str(coeff)] + parts))
    terms.sort(key=lambda t: 1 if t.startswith('-') else 0)
    return '+'.join(terms).replace('+-', '-')


def _find_shared_sums(expr, iso_vars, prelude, start_count=0, sum_map=None, prefix=''):
    """Phase 1: Find shared sums across components and extract them."""
    array_count = sum(1 for e in expr if isinstance(e, list) and e)
    if not iso_vars or array_count < 2:
        return start_count

    res_map = {}
    used = set()
    sum_count = start_count

    for ci, e in enumerate(expr):
        if not isinstance(e, list):
            continue
        for v in iso_vars:
            r_terms, r_idx = [], []
            for ti, t in enumerate(e):
                idx = -1
                for fi in range(1, len(t)):
                    if t[fi] == v:
                        idx = fi
                        break
                if idx < 0:
                    continue
                r_terms.append(t[:idx] + t[idx+1:])
                r_idx.append(ti)
            if len(r_terms) < 2:
                continue

            sizes = [len(r_terms)]
            if len(r_terms) == 4:
                sizes.append(3)

            for sz in sizes:
                subsets = ([list(range(len(r_terms)))] if sz == len(r_terms)
                           else [[1,2,3], [0,2,3], [0,1,3], [0,1,2]])
                for si in subsets:
                    sub = [r_terms[i] for i in si]
                    sub_i = [r_idx[i] for i in si]

                    g = math.gcd(*(int(t[0]) for t in sub)) or 1  # Floats below one all truncate to zero.

                    norm = [[t[0] // g if isinstance(t[0], int) else t[0] / g, *t[1:]]
                            for t in sub]
                    norm.sort(key=lambda t: ','.join(str(x) for x in t[1:]))
                    sign = 1
                    if norm[0][0] < 0:
                        norm = [[-t[0], *t[1:]] for t in norm]
                        sign = -1

                    key = '|'.join(','.join(str(x) for x in t) for t in norm)
                    if key not in res_map:
                        res_map[key] = []
                    res_map[key].append({
                        'comp': ci, 'v': v, 'sign': sign, 'gcd': g,
                        'idx': sub_i, 'norm': [list(t) for t in norm]
                    })

    cands = []
    for key, occs in res_map.items():
        cs = {o['comp'] for o in occs}
        if len(cs) >= 2:
            cands.append({'key': key, 'occs': occs, 'score': len(cs) * 10 + len(occs)})
    cands.sort(key=lambda c: -c['score'])

    replacements = []
    for cand in cands:
        valid = [o for o in cand['occs']
                 if not any((o['comp'], i) in used for i in o['idx'])]
        vc = {o['comp'] for o in valid}
        if len(vc) < 2:
            continue

        sn = f'{prefix}t{sum_count}'
        sum_count += 1
        norm = cand['occs'][0]['norm']
        prelude.append((sn, [list(t) for t in norm]))

        if (sum_map is not None and len(norm) == 2 and norm[0][0] == 1 and abs(norm[1][0]) == 1
                and len(norm[0]) == 2 and len(norm[1]) == 2):
            # offset_sign: +1 for difference (t=a-b → a=t+b), -1 for sum (t=a+b → a=t-b)
            offset_sign = 1 if norm[1][0] < 0 else -1
            sum_map[norm[0][1]] = {'tn': sn, 'offset': norm[1][1], 'offset_sign': offset_sign}

        for occ in valid:
            for i in occ['idx']:
                used.add((occ['comp'], i))
            replacements.append({
                'comp': occ['comp'],
                'indices': occ['idx'],
                'term': [occ['gcd'] * occ['sign'], occ['v'], sn]
            })

    repls_by_comp = defaultdict(list)
    for r in replacements:
        repls_by_comp[r['comp']].append(r)

    for ci in range(len(expr)):
        e = expr[ci]
        if not isinstance(e, list):
            continue
        repls = repls_by_comp[ci]
        if not repls:
            continue
        remove_set = set()
        for r in repls:
            for i in r['indices']:
                remove_set.add(i)
        new_terms = [t for i, t in enumerate(e) if i not in remove_set]
        for r in repls:
            new_terms.append(r['term'])
        e.clear()
        e.extend(new_terms)

    return sum_count


def _isolate(expr, iso_list):
    """Phase 2: Factor out variables in iso_list."""
    for p in iso_list:
        for e in expr:
            if not isinstance(e, list):
                continue

            terms_with_p, terms_without_p = [], []
            for product in e:
                if isinstance(p, str):
                    # String variable: skip nested terms, search from position 1
                    if isinstance(product[-1], list):
                        terms_without_p.append(product)
                        continue
                    try:
                        idx_p = product.index(p, 1)
                    except ValueError:
                        terms_without_p.append(product)
                        continue
                    r = product[:idx_p] + product[idx_p+1:]
                    if len(r) > 1 and isinstance(r[0], str):
                        r = [1] + r
                    terms_with_p.append(list(r))
                else:
                    # Numeric p: match coefficient at position 0 (like JS indexOf)
                    coeff = product[0] if isinstance(product[0], (int, float, Fraction)) else None
                    if coeff == p:
                        # Positive: remove coefficient, prepend 1 if next is string
                        r = list(product[1:])
                        if not r or isinstance(r[0], str):
                            r = [1] + r
                        terms_with_p.append(r)
                    elif coeff is not None and coeff == -p:
                        # Negative: keep full term, map -p to -1
                        r = list(product)
                        r[0] = -1
                        terms_with_p.append(r)
                    else:
                        terms_without_p.append(product)

            if len(terms_with_p) <= 1:
                continue

            # Find common factors across all terms_with_p
            common_count, common_elem = {}, {}
            for t in terms_with_p:
                this_run = set()
                for f in t:
                    n = str(f).lstrip('-')
                    if n in ('1', ''):
                        continue
                    if n not in this_run:
                        common_count[n] = common_count.get(n, 0) + 1
                        common_elem[n] = (-f if isinstance(f, (int, float)) and f < 0 else f)
                        this_run.add(n)
            common = [common_elem[n] for n, c in common_count.items()
                      if c == len(terms_with_p)]

            if common:
                for t in terms_with_p:
                    for cf in common:
                        if cf == p or cf == 1:
                            continue
                        if cf in t:
                            idx = t.index(cf)
                            if idx == 0:
                                t[idx] = 1
                            else:
                                t.pop(idx)
                        elif isinstance(cf, (int, float)) and -cf in t:
                            idx = t.index(-cf)
                            if idx == 0:
                                t[idx] = -1
                            else:
                                t.pop(idx)

            # Factor out -1 if all inner terms negative
            all_neg = not any(
                isinstance(t[0], str) or (isinstance(t[0], (int, float)) and t[0] > 0)
                for t in terms_with_p
            )
            sign = []
            if all_neg:
                sign = [-1]
                for t in terms_with_p:
                    t[0] *= -1

            cf = [x for x in common if x != p and x != 1]
            has_num_coeff = (cf and not isinstance(cf[0], str)) or bool(sign)
            prefix = [] if has_num_coeff else [1]
            new_term = prefix + cf + sign + [p, terms_with_p]

            e.clear()
            e.extend(terms_without_p + [new_term])


def _walk_terms(expr):
    """Yield all leaf terms in a (possibly nested) polynomial structure."""
    for term in expr:
        if term and isinstance(term[-1], list):
            yield from _walk_terms(term[-1])
        else:
            yield term


def _find_shared_products(expr, prot, prelude, prefix=''):
    """Phase 3: Find repeated factor pairs and extract them."""
    prods = {}
    prot_set = set(prot or [])

    def count_pairs(term):
        seen = set()
        for i in range(1, len(term) - 1):
            for j in range(i + 1, len(term)):
                ti, tj = term[i], term[j]
                if isinstance(ti, list) or isinstance(tj, list):
                    continue
                if '(' in str(ti) or '(' in str(tj):
                    continue
                if ti in prot_set or tj in prot_set:
                    continue
                key = (ti, tj)
                if key not in seen:
                    seen.add(key)
                    prods[key] = prods.get(key, 0) + 1

    for e in expr:
        if isinstance(e, list):
            for term in _walk_terms(e):
                count_pairs(term)

    prod_list = [k for k, v in prods.items() if v > 1]

    def substitute_pairs(term):
        i = 1
        while i < len(term) - 1:
            j = i + 1
            while j < len(term):
                ti, tj = term[i], term[j]
                if isinstance(ti, list) or isinstance(tj, list):
                    j += 1
                    continue
                if '(' in str(ti) or '(' in str(tj):
                    j += 1
                    continue
                if prods.get((ti, tj), 0) > 1:
                    combined = f'{prefix}{ti}_{tj}'
                    term[i] = combined
                    term.pop(j)
                else:
                    j += 1
            i += 1

    for e in expr:
        if isinstance(e, list):
            for term in _walk_terms(e):
                substitute_pairs(term)

    for k in prod_list:
        combined = f'{prefix}{k[0]}_{k[1]}'
        prelude.append((combined, [[1, k[0], k[1]]]))


def _substitute_extracted(expr, sum_map):
    """Phase 4: Substitute extracted sums to reveal more shared structure."""
    for ci in range(len(expr)):
        e = expr[ci]
        if not isinstance(e, list):
            continue
        new_terms, changed = [], False
        for t in e:
            sub_idx = -1
            for fi in range(1, len(t)):
                if t[fi] in sum_map:
                    sub_idx = fi
                    break
            if sub_idx < 0:
                new_terms.append(t)
                continue
            changed = True
            info = sum_map[t[sub_idx]]
            coeff = t[0]
            rest = t[1:sub_idx] + t[sub_idx+1:]
            # offset_sign: +1 for difference (t=a-b → a=t+b, both positive)
            #              -1 for sum (t=a+b → a=t-b, offset is negated)
            offset_sign = info.get('offset_sign', 1)
            new_terms.append([coeff, *sorted(rest + [info['tn']])])
            new_terms.append([coeff * offset_sign, *sorted(rest + [info['offset']])])
        if not changed:
            continue
        simplified = tree_sum((Polynomial([t]) for t in new_terms), Polynomial([]))
        if not simplified:
            e.clear()
        else:
            e.clear()
            e.extend(list(t) for t in simplified.args)


def _detect_linear_deps(expr):
    """Phase 5: Detect if heaviest component is a linear combo of others."""
    norm = []
    for e in expr:
        if not isinstance(e, list):
            norm.append(e)
        else:
            norm.append(tree_sum((Polynomial([t]) for t in _walk_terms(e)), Polynomial([])))

    heaviest, max_weight = -1, 0
    for i, n in enumerate(norm):
        if not isinstance(n, Polynomial):
            continue
        w = sum(len(t) for t in n.args)
        if w > max_weight:
            max_weight = w
            heaviest = i

    if heaviest < 0 or max_weight <= 6:
        return None

    other_vars = set()
    for i, n in enumerate(norm):
        if i == heaviest or not isinstance(n, Polynomial):
            continue
        for t in n.args:
            for j in range(1, len(t)):
                other_vars.add(t[j])

    exclusive_vars = set()
    for t in norm[heaviest].args:
        for j in range(1, len(t)):
            if t[j] not in other_vars:
                exclusive_vars.add(t[j])

    if not exclusive_vars:
        return None

    remainder = norm[heaviest]
    deps, used_comps = [], set()

    for cv in exclusive_vars:
        for oi in range(len(norm)):
            if oi == heaviest or oi in used_comps or not isinstance(norm[oi], Polynomial):
                continue
            prod_p = norm[oi] * Polynomial([[1, cv]])

            r_plus = remainder + prod_p
            r_minus = remainder - prod_p

            cur_len = len(remainder)
            plus_len = len(r_plus)
            minus_len = len(r_minus)

            if plus_len < cur_len:
                remainder = r_plus
                deps.append({'cv': cv, 'comp': oi, 'sign': 1})
                used_comps.add(oi)
                break
            elif minus_len < cur_len:
                remainder = r_minus
                deps.append({'cv': cv, 'comp': oi, 'sign': -1})
                used_comps.add(oi)
                break

    if remainder != 0:
        return None
    return {'heaviest': heaviest, 'deps': deps}


def poly_cse(expr, prot=None, iso=None):
    """
    Common Subexpression Elimination for raw polynomial args lists.

    Ported from polynomial.js.

    :param expr: list of raw polynomial args lists (each [[coeff, var, ...], ...] or 0).
                 Modified in-place.
    :param prot: protected variable names (won't be combined in products).
    :param iso: variable names to use for sum detection and isolation.
    :return: (prelude, expr) where prelude is a list of assignment strings.
    """
    if not isinstance(expr, list):
        return [], expr

    # Deep-copy each component (and its monomials) so in-place mutations in the
    # CSE phases don't affect the caller's data, and so tuple-form Polynomial.args
    # passed in get converted to mutable lists for _isolate / _substitute_extracted.
    expr = [[list(t) for t in e] if isinstance(e, (list, tuple)) else e for e in expr]

    prelude = []
    iso_vars = [x for x in (iso or []) if isinstance(x, str)]
    iso_nums = [x for x in (iso or []) if not isinstance(x, str)]
    # Temporaries start with a prefix that no variable starts with, so they cannot share a name with one.
    prefix = '_'
    while any(v.startswith(prefix) for v in iso_vars):
        prefix += '_'

    # Phase 1: Find shared sums
    sum_map = {}
    has_mixed = _find_shared_sums(expr, iso_vars, prelude, 0, sum_map, prefix)

    # Phase 2: Substitute extracted sums and find more shared structure
    if has_mixed and sum_map:
        _substitute_extracted(expr, sum_map)
        t_vars = list({v['tn'] for v in sum_map.values()})
        sum_map2 = {}
        r2 = _find_shared_sums(expr, t_vars, prelude, has_mixed, sum_map2, prefix)
        has_mixed = max(has_mixed, r2)
        if sum_map2:
            _substitute_extracted(expr, sum_map2)

    # Phase 3: Detect linear dependencies (before isolation)
    dep = _detect_linear_deps(expr) if has_mixed else None

    # Phase 4: Isolate variables
    iso_list = (list(reversed(iso_vars)) + iso_nums if has_mixed
                else list(prot or []) + list(reversed(iso_vars)) + iso_nums)
    _isolate(expr, iso_list)

    # Apply linear dependencies (after isolation)
    if dep:
        for d in dep['deps']:
            rn = f"{prefix}u{d['comp']}"
            prelude.append((rn, list(expr[d['comp']])))
            expr[d['comp']] = [[1, rn]]
        expr[dep['heaviest']] = [[-d['sign'], d['cv'], f"{prefix}u{d['comp']}"]
                                  for d in dep['deps']]

    # Phase 5: Find shared products
    _find_shared_products(expr, prot, prelude, prefix)

    return prelude, expr


def compare(a, b):
    """ Order two monomials, for sorting the terms of a :class:`Polynomial`. """
    if a is None: return 1
    if b is None: return -1

    la = len(a)
    lb = len(b)
    l = min(la, lb)
    for i in range(1, l):
        if a[i] < b[i]: return -1
        elif a[i] > b[i]: return 1
    return la - lb


class Polynomial:
    """ A polynomial, stored as a tuple of monomials, each a coefficient followed by its symbols. """
    __slots__ = ('args',)

    def __init__(self, coeff):
        if isinstance(coeff, self.__class__):
            self.args = coeff.args
        elif isinstance(coeff, (list, tuple)):
            self.args = tuple(tuple(m) for m in coeff)
        elif isinstance(coeff, (int, float, Fraction)):
            self.args = ((coeff,),)
        elif isinstance(coeff, str):
            self.args = ((1, coeff),) if coeff[0] != "-" else ((-1, coeff[1:]),)
        else:
            raise TypeError(f'Cannot build a {type(self).__name__} out of a {type(coeff).__name__}.')

    @classmethod
    def fromname(cls, name):
        return cls([[1, name]])

    def __len__(self):
        return len(self.args)

    def __getitem__(self, item):
        return self.args[item]

    def __eq__(self, other):
        if other == 0 and (not self.args or self.args == ((0,),)): return True
        if other == 1 and self.args == ((1,),): return True
        if self.__class__ != other.__class__: return False
        return self.args == other.args

    def __hash__(self):
        return hash(self.args)

    def __add__(self, other):
        if other == 0:
            return self
        if not isinstance(other, self.__class__):
            other = self.__class__(other)

        ai = bi = 0
        al = len(self)
        bl = len(other)
        res = []

        while not (ai == al and bi == bl):
            ea = self[ai] if ai < al else None
            eb = other[bi] if bi < bl else None
            diff = compare(ea, eb)
            if diff < 0:
                res.append(ea)
                ai += 1
            elif diff > 0:
                res.append(eb)
                bi += 1
            else:
                new_coeff = ea[0] + eb[0]
                if new_coeff != 0:
                    res.append((new_coeff, *ea[1:]))
                ai += 1
                bi += 1
        return self.__class__(res)

    def __radd__(self, other):
        return self.__add__(other)

    def __mul__(self, other):
        if self == 0 or other == 0:
            return self.__class__([])

        if not isinstance(other, self.__class__):
            other = self.__class__(other)

        res = []
        al = len(self)
        bl = len(other)
        for ai, bi in itertools.product(range(al), range(bl)):
            A = self[ai]
            B = other[bi]
            C = [A[0] * B[0]]
            i = 1
            j = 1
            while i < len(A) or j < len(B):
                ea = A[i] if i < len(A) else None
                eb = B[j] if j < len(B) else None
                # if ea is None and eb is None: break
                if eb is None or (ea is not None and ea < eb):
                    if isinstance(ea, str): C.append(ea)
                    else: C[0] *= ea
                    i += 1
                else:
                    if isinstance(eb, str): C.append(eb)
                    else: C[0] *= eb
                    j += 1
            res.append(Polynomial([C]))
        return tree_sum(res, Polynomial([]))

    __rmul__ = __mul__

    def __neg__(self):
        return self.__class__([[-monomial[0], *monomial[1:]] for monomial in self.args])

    def __pos__(self):
        return self

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    def __pow__(self, power, modulo=None):
        *_, last = power_supply(self, power)
        return last

    def __truediv__(self, other):
        if isinstance(other, self.__class__):
            return RationalPolynomial(self, other)
        return self * (Fraction(1, other) if isinstance(other, int) else 1 / other)

    def __str__(self):
        return poly_format(self.args)

    def tosympy(self):
        """ Return a sympy version of this Polynomial. """
        def _to_sym(s):
            if isinstance(s, (list, tuple)):
                return Polynomial(s).tosympy()
            if isinstance(s, ElementaryFunction):
                function = getattr(sympy, s.name, None)
                if not callable(function):
                    function = sympy.Function(s.name)
                return function(*(arg.tosympy() for arg in s.args), *s.params)
            return Symbol(s) if isinstance(s, str) else s
        preprocessed = (monomial if len(monomial) == 1 else monomial[1:] if monomial[0] == 1 else monomial
                        for monomial in self.args)
        sympified = ([_to_sym(s) for s in monomial] for monomial in preprocessed)
        terms = (Mul(*monomial, evaluate=True) for monomial in sympified)
        res = Add(*terms, evaluate=True)
        return res

    def __bool__(self):
        if len(self.args) == 1:
            return bool(self.args[0][0])
        return bool(self.args)

    def collect(self, symbols: Collection[str]) -> dict[tuple[str, ...], "Polynomial"]:
        """Group terms by their monomial in the chosen symbol names.

        Write the polynomial as a sum of products c_m * m, where m uses
        only the chosen symbols and c_m is a polynomial in the remaining
        symbols. Return a dict mapping each tuple of factors of m to c_m.
        Repeated names encode powers and the empty tuple denotes 1.

        For example, collecting a*x**2 + b*x**2 + c in {'x'} gives
        keys ('x', 'x') and (), with Polynomial values a + b and c.
        """
        collected = {}
        chosen = lambda f: f in symbols or isinstance(f, ElementaryFunction) and f.depends_on(symbols)
        for coeff, *factors in self.args:
            monomial = tuple(f for f in factors if chosen(f))
            collected[monomial] = collected.get(monomial, 0) + self.__class__([[coeff, *(f for f in factors if not chosen(f))]])
        return collected

    def extract_coefficients(self, symbols: Collection[str],
                             name_for: Callable[["RationalPolynomial"], "Polynomial"]) -> "Polynomial":
        """Return this polynomial with symbolic coefficients replaced by names.

        For each term c_m * m from collect(symbols), keep numeric c_m
        inline. For symbolic c_m, call name_for(RationalPolynomial(c_m))
        and use the Polynomial it returns as the coefficient of m.
        Substituting each name's value recovers the original polynomial.

        For example, if name_for represents a + b by K0, extracting in
        {'x', 'y'} rewrites a*x + b*x + 2*y as K0*x + 2*y.
        """
        return _replace_coefficients(self.collect(symbols), symbols, name_for)

    def diff(self, var):
        """Differentiate with respect to var (string or Polynomial.fromname(string))."""
        if isinstance(var, self.__class__):
            var_name = var.args[0][1]
        elif hasattr(var, 'numer') and var.denom == 1:  # RationalPolynomial
            var_name = var.numer.args[0][1]
        else:
            var_name = var

        result = []
        for monomial in self.args:
            variables = monomial[1:]
            n = variables.count(var_name)
            if n == 0:
                continue
            new_vars = list(variables)
            new_vars.remove(var_name)
            result.append(self.__class__([[n * monomial[0]] + new_vars]))
        return tree_sum(result, self.__class__([]))


class RationalPolynomial:
    """ A ratio of two :class:`Polynomial`'s. """
    __slots__ = ('numer', 'denom')

    def __init__(self, numer, denom=None):
        if isinstance(numer, self.__class__):
            orig = numer
            numer = orig.numer
            denom = orig.denom
        elif isinstance(numer, (list, tuple)):
            numer = Polynomial(numer)
        elif isinstance(numer, (int, float)):
            numer = Polynomial([[numer]])
        if denom is None:
            denom = Polynomial([[1]])
        elif isinstance(denom, (list, tuple)):
            denom = Polynomial(denom)

        for role, part in (('numerator', numer), ('denominator', denom)):
            if not isinstance(part, Polynomial):
                raise TypeError(f'Cannot build a {type(self).__name__} with a {type(part).__name__} as its {role}.')
        self.numer = numer
        self.denom = denom

    @classmethod
    def fromname(cls, name):
        return cls([[1, name]])

    def __eq__(self, other):
        if other == 0 and (self.numer == 0): return True
        if other == 1 and (self.numer == 1 and self.denom == 1): return True
        if self.__class__ != other.__class__: return False
        return self.numer == other.numer and self.denom == other.denom

    def __hash__(self):
        return hash((self.numer, self.denom))

    def __add__(self, other):
        if not isinstance(other, (RationalPolynomial, Number)):
            return NotImplemented
        if not isinstance(other, self.__class__):
            other = self.__class__(other)

        if other == 0: return self
        if self == 0: return other

        na, da = self.numer, self.denom
        nb, db = other.numer, other.denom

        if len(da) == len(db) and da == db:
            nn = na + nb
            nd = da
        else:
            nn, nd = na * db + nb * da, da * db

        if nn == 0: return RationalPolynomial([])
        if len(nn) == len(nd) and nn == nd: return RationalPolynomial([[1]])
        return RationalPolynomial(nn, nd)

    def __radd__(self, other):
        return self.__add__(other)

    def __mul__(self, other):
        if not isinstance(other, (RationalPolynomial, Number)):
            return NotImplemented
        if not isinstance(other, self.__class__):
            other = self.__class__([[other]])

        if self == 0: return self
        if other == 0: return other
        if other == 1: return self
        if self == 1: return other

        na, da = self.numer, self.denom
        nb, db = other.numer, other.denom
        numer, denom = na * nb, da * db

        if numer == 0: return RationalPolynomial([[0]])
        if len(numer) == len(denom) and numer == denom: return RationalPolynomial([[1]])
        if len(numer) == 1 and len(denom) == 1:
            # Remove common factors from simple expressions
            fl1, fl2 = numer[0], denom[0]
            nnn, nnd = [fl1[0]], [fl2[0]]
            p1 = p2 = 1
            while p1 < len(fl1) or p2 < len(fl2):
                f1 = fl1[p1] if p1 < len(fl1) else None
                f2 = fl2[p2] if p2 < len(fl2) else None
                if f1 == f2:
                    p1 += 1; p2 += 1; continue;
                if f2 is None or (f1 is not None and f1 < f2):
                    nnn.append(f1); p1 += 1;
                else:
                    nnd.append(f2); p2 += 1;
            return self.__class__([nnn], [nnd])
        return self.__class__(numer, denom)

    __rmul__ = __mul__

    def inv(self):
        if self == 0: return 0
        return self.__class__(self.denom, self.numer)

    def __truediv__(self, other):
        if not isinstance(other, (RationalPolynomial, Number)):
            return NotImplemented
        if isinstance(other, self.__class__):
            return self * other.inv()
        return self.__class__(self.numer / other, self.denom)

    def __rtruediv__(self, other):
        return self.__class__(other * self.denom, self.numer)

    def __neg__(self):
        return self.__class__(-self.numer, self.denom)

    def __pos__(self):
        return self

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    def __pow__(self, power, modulo=None):
        if power < 0:
            *_, last = power_supply(self, -power)
            return 1 / last
        if power == 0.5:
            return sqrt(self)
        *_, last = power_supply(self, power)
        return last

    def __str__(self):
        numer_str = f"({self.numer})" if len(self.numer) > 1 else f"{self.numer}"
        if self.denom.args == ((1,),):
            return numer_str
        denom_str = f"({self.denom})" if len(self.denom) > 1 else f"{self.denom}"
        return f"(({numer_str}) / ({denom_str}))"

    __repr__ = __str__

    def tosympy(self):
        """ Return a sympy version of this Polynomial. """
        return self.numer.tosympy() / self.denom.tosympy()

    def extract_coefficients(self, symbols: Collection[str],
                             name_for: Callable[["RationalPolynomial"], "Polynomial"]) -> "RationalPolynomial":
        """Return a ratio with coefficients named as in Polynomial.extract_coefficients.

        If the denominator d is independent of the chosen symbols, write
        the ratio as a sum of (c_m / d) * m. A nonunit d is included in
        every nonzero coefficient passed to name_for, and the returned
        RationalPolynomial has denominator 1. For example, extracting in
        {'x'} from (a*x + b)/d names a/d and b/d.

        If d depends on a chosen symbol, rewrite numerator and denominator
        separately and return their ratio, using the same callback for both.
        For example, extracting in {'x'} from (a*x + 1)/(x + a) with a
        named K0 gives (K0*x + 1)/(x + K0).
        """
        denominator = self.denom.collect(symbols)
        if denominator.keys() <= {()}:
            return RationalPolynomial(_replace_coefficients(self.numer.collect(symbols), symbols, name_for, self.denom))
        return RationalPolynomial(self.numer.extract_coefficients(symbols, name_for),
                                  _replace_coefficients(denominator, symbols, name_for))

    def diff(self, var):
        """Differentiate with respect to var (string or Polynomial.fromname(string)).

        Elementary functions contribute by the chain rule.
        """
        return sum((self._partial(f) * f.diff(var) for f in self.elementary_functions()), self._partial(var))

    def elementary_functions(self) -> set["ElementaryFunction"]:
        """ The elementary functions among the factors of this ratio, not those inside their arguments. """
        return {f for polynomial in (self.numer, self.denom) for _, *factors in polynomial.args for f in factors if isinstance(f, ElementaryFunction)}

    def _partial(self, var):
        """ The derivative by var with every other factor held fixed, elementary functions included. """
        f, g = self.numer, self.denom
        fp = f.diff(var)
        gp = g.diff(var)
        numer = fp * g - f * gp
        if numer == 0:
            return self.__class__([])
        denom = g * g
        return self.__class__(numer, denom)

    def __bool__(self):
        return self.numer.__bool__()


def rat_poly_name(v):
    """Return the variable name string for a simple :class:`RationalPolynomial` symbol, or ``'_'``."""
    numer_args = getattr(getattr(v, 'numer', None), 'args', None)
    if (numer_args and len(numer_args) == 1
            and len(numer_args[0]) == 2
            and numer_args[0][0] == 1):
        return str(numer_args[0][1])
    return '_'


def rat_poly_names(values) -> list[str]:
    """Names of the RationalPolynomial symbols in nested `values`, in order."""
    return [rat_poly_name(v) for v in sympy.flatten(values)]


class ElementaryFunction(str):
    """A symbol whose value is an elementary function of rational
    polynomials, such as cos(x1).

    It is a factor of a monomial like any other symbol, and knows its
    partial derivatives, so it differentiates by the chain rule. The
    params are constants of a family of functions, such as the order k
    of stumpff(x, k), and are written into the generated code.
    """
    def __new__(cls, name: str, args: tuple[RationalPolynomial, ...], partials: tuple[Callable, ...], params: tuple = ()):
        self = super().__new__(cls, f"{name}({', '.join([*map(str, args), *map(repr, params)])})")
        self.name, self.args, self.partials, self.params = name, args, partials, params
        return self

    def __getnewargs__(self):
        return self.name, self.args, self.partials, self.params

    def diff(self, var) -> RationalPolynomial:
        """ Differentiate with respect to var by the chain rule. """
        return sum(partial(*self.args, *self.params) * arg.diff(var) for partial, arg in zip(self.partials, self.args))

    def depends_on(self, symbols: Collection[str]) -> bool:
        """ Whether an argument contains any of the symbols, also inside nested elementary functions. """
        return any(f in symbols or isinstance(f, ElementaryFunction) and f.depends_on(symbols)
                   for arg in self.args for polynomial in (arg.numer, arg.denom) for _, *factors in polynomial.args for f in factors)


def elementary_function(name: str, *partials: Callable) -> Callable:
    """Make an elementary function from its name and its partial
    derivatives, one for each variable argument.

    The partial derivatives are written in terms of other elementary
    functions, as in cos = elementary_function('cos', lambda x: -sin(x)).
    On rational polynomials the function gives an
    :class:`ElementaryFunction`, which generated code looks up by name
    in the runtime namespace. A multivector argument leaves evaluation
    to its algebra, which differentiates the function if the algebra
    holds hyper-dual numbers. Without partial derivatives all arguments
    are variable and differentiation raises a TypeError.

    Arguments after the variable ones are constants that select a
    member of a family, as in stumpff(x, k), and are passed on to the
    partial derivatives, as in
    lambda x, k: (k * stumpff(x, k + 2) - stumpff(x, k + 1)) / 2.
    """
    def missing(*args):
        raise TypeError(f'The elementary function {name} has no derivative; register one with alg.codegen.register_derivative({name!r}, derivative).')

    def function(*args):
        derivatives = partials or (missing,) * len(args)
        args, params = args[:len(derivatives)], args[len(derivatives):]
        algebra = next((x.algebra for x in args if hasattr(x, 'algebra')), None)
        if algebra is not None:
            apply = getattr(algebra, '_apply_elementary_function', None)
            if apply is None:
                raise TypeError(f'Use symbolic=True to call alg.codegen.{name} on coefficients inside a geometric function.')
            return apply(function, derivatives, args, params)
        args = tuple(x if isinstance(x, RationalPolynomial) else RationalPolynomial(Polynomial(x)) for x in args)
        return RationalPolynomial.fromname(ElementaryFunction(name, args, derivatives, params))
    function.__name__ = function.__qualname__ = name
    return function


cos = elementary_function('cos', lambda x: -sin(x))
sin = elementary_function('sin', lambda x: cos(x))
sqrt = elementary_function('sqrt', lambda x: 1 / (2 * sqrt(x)))
stumpff = elementary_function('stumpff', lambda z, k: (k * stumpff(z, k + 2) - stumpff(z, k + 1)) / 2)
atan2c = elementary_function('atan2c', lambda z, c, k: atan2c(z, c, k + 1), lambda z, c, k: (-1) ** (k + 1) * math.factorial(k) / (z + c * c) ** (k + 1))


def _replace_coefficients(collected: Mapping[tuple[str, ...], Polynomial],
                          symbols: Collection[str],
                          name_for: Callable[[RationalPolynomial], Polynomial],
                          denom: Polynomial | None = None) -> Polynomial:
    if denom is None:
        denom = Polynomial(1)
    result = Polynomial([])
    for monomial, coefficient in collected.items():
        if coefficient and (denom != 1 or any(len(term) > 1 for term in coefficient.args)):
            coefficient = name_for(RationalPolynomial(coefficient, denom))
        # The coefficients inside the arguments of an elementary function get names too, or the code that applies them could not see them.
        monomial = [ElementaryFunction(f.name, tuple(arg.extract_coefficients(symbols, name_for) for arg in f.args), f.partials, f.params) if isinstance(f, ElementaryFunction) else f for f in monomial]
        result += coefficient * Polynomial([[1, *sorted(monomial)]])
    return result


def extract_coefficients(
    exprs: Iterable[RationalPolynomial | Polynomial | int | float | Fraction | str | list | tuple],
    symbols: Collection[str],
    prefix: str,
) -> tuple[list[RationalPolynomial], list[RationalPolynomial]]:
    """Rewrite expressions in the chosen symbols using one shared set of coefficient names.

    Return (coefficients, rewritten) in input traversal order. Substituting
    coefficients[i] for the symbol prefix + str(i) in each rewritten ratio
    recovers the corresponding input. Opposite coefficients share a name
    with opposite signs. The caller supplies a prefix that keeps these
    names distinct from the input symbols.
    """
    names: dict[RationalPolynomial, str] = {}

    def name_for(coefficient: RationalPolynomial) -> Polynomial:
        if coefficient not in names and -coefficient in names:
            return Polynomial([[-1, names[-coefficient]]])
        return Polynomial([[1, names.setdefault(coefficient, f'{prefix}{len(names)}')]])

    rewritten = []
    for expr in exprs:
        if not isinstance(expr, RationalPolynomial):
            expr = RationalPolynomial(Polynomial(expr))
        rewritten.append(expr.extract_coefficients(symbols, name_for))
    return list(names), rewritten
