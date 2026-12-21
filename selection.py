"""Parent selection and elitism (spec V1.7, Section 15)."""
from fitness import rank

TOURNAMENT_SIZE = 3
ELITISM = 2


def tournament(rng, evals, k=TOURNAMENT_SIZE):
    """Pick k random programs (with replacement); the best one wins.

    Uses exactly k draws from rng, so the draw order stays fixed.
    Ties are broken by Evaluation.key, never by chance.
    """
    contenders = [evals[rng.randrange(len(evals))] for _ in range(k)]
    return min(contenders, key=lambda e: e.key)


def elites(evals, n=ELITISM):
    """The n best programs, copied unchanged into the next generation."""
    return rank(evals)[:n]
