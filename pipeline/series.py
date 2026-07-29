import math
import random

# T9: Bo-N series-win math
#
# VCT matches are best-of-N maps (N odd: 1, 3, 5), not single maps. Given a per-map win
# probability p (assumed i.i.d. across maps — no map-pick/ban dependence modeled), this derives
# the probability of winning the series analytically instead of simulating it.
#
# Trick: instead of stopping the series once a team clinches (N+1)/2 wins, imagine playing all N
# maps regardless and taking the majority. For odd N this gives the identical win probability,
# because whichever team leads after the deciding map also holds the majority after all N maps —
# so a play-all-N binomial tail sum equals the stop-early series probability.

# Module 1: analytic probability of winning a best-of-N series given a per-map win probability
def series_win_prob(p, best_of):
    wins_needed = (best_of + 1) // 2
    return sum(
        math.comb(best_of, k) * (p ** k) * ((1 - p) ** (best_of - k))
        for k in range(wins_needed, best_of + 1)
    )

# Module 2: exact map-score distribution, e.g. {(3, 0): 0.34, (3, 1): 0.22, (3, 2): 0.12, ...}
# for a best-of-5 (loser's count only goes up to wins_needed - 1, since the series ends there)
def score_distribution(p, best_of):
    wins_needed = (best_of + 1) // 2
    dist = {}
    for winner_losses in range(wins_needed):
        # series ends the moment a team reaches wins_needed, so the last map is always
        # won by the winner, and the winner_losses maps lost are distributed among the
        # first (wins_needed - 1 + winner_losses) maps
        games_before_last = wins_needed - 1 + winner_losses
        ways = math.comb(games_before_last, winner_losses)
        winner_win_prob = ways * (p ** (wins_needed - 1)) * ((1 - p) ** winner_losses) * p
        dist[(wins_needed, winner_losses)] = winner_win_prob
    return dist

# Module 3: Monte Carlo simulation, used only to verify the analytic formula above
def simulate_series_win_prob(p, best_of, n_sims=200_000):
    wins_needed = (best_of + 1) // 2
    wins = 0
    for _ in range(n_sims):
        a_wins = b_wins = 0
        while a_wins < wins_needed and b_wins < wins_needed:
            if random.random() < p:
                a_wins += 1
            else:
                b_wins += 1
        if a_wins == wins_needed:
            wins += 1
    return wins / n_sims

# Module 4: verify the analytic formula against simulation across a spread of probabilities/formats
def verify_series_math():
    for best_of in (1, 3, 5):
        for p in (0.5, 0.6, 0.75, 0.9):
            analytic = series_win_prob(p, best_of)
            simulated = simulate_series_win_prob(p, best_of)
            dist_sum = sum(score_distribution(p, best_of).values())
            print(
                f"Bo{best_of} p={p}: analytic={analytic:.4f} | "
                f"simulated={simulated:.4f} | score_dist_sum={dist_sum:.4f}"
            )

if __name__ == "__main__":
    verify_series_math()
