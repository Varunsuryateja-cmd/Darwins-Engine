"""Parent selection and elitism (spec V1.7, Section 15)."""
from fitness import rank

TOURNAMENT_SIZE = 3
ELITISM = 2


def tournament_index(rng, evals, k=TOURNAMENT_SIZE):
    """Pick k random positions (with replacement); return the winner's position.

    Uses exactly k draws from rng, so the draw order stays fixed.
    Ties are broken by Evaluation.key, never by chance. If two contenders have
    identical keys, the one drawn first wins.
    """
    contenders = [rng.randrange(len(evals)) for _ in range(k)]
    return min(contenders, key=lambda i: evals[i].key)


def tournament(rng, evals, k=TOURNAMENT_SIZE):
    """Same as tournament_index, but returns the winning Evaluation."""
    return evals[tournament_index(rng, evals, k)]


def elite_indexes(evals, n=ELITISM):
    """Positions of the n best programs, best first (ties per Evaluation.key,
    then by position, so the order is always the same)."""
    order = sorted(range(len(evals)), key=lambda i: evals[i].key)
    return order[:n]


def elites(evals, n=ELITISM):
    """The n best programs, copied unchanged into the next generation."""
    return rank(evals)[:n]
