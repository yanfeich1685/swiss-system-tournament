import collections
import csv
import math
import os
import time
import networkx as nx
import gurobipy as gp
from gurobipy import GRB, quicksum
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns


DATA_VERIFY = True
ROUNDS = 11
BIG = 1e6
DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'grand_swiss_games.csv')

sns.set_theme(style='whitegrid', context='paper', font_scale=1.05)
ROUND_PALETTE = sns.color_palette('tab10', n_colors=ROUNDS - 1)


def smart_round(a):
    if abs(a - round(a)) < 1e-6:
        return round(a)
    return round(a, 3)


def load_all():
    gathered = collections.defaultdict(list)
    names_by_year = collections.defaultdict(set)
    
    with open(DATA_FILE, newline='', encoding='utf-8') as handle:
        reader = csv.reader(handle)
        next(reader)        
        for year_s, rnd_s, board_s, w, b, result_s, walkover_s in reader:
            year, rnd = int(year_s), int(rnd_s)
            names_by_year[year].add(w)
            names_by_year[year].add(b)
            wp = float(result_s)
            wk = int(walkover_s)
            if wk == 2:  # Double default. Both players absent. Both got 0 point.
                bp = 0
            else:
                bp = 1 - wp
            # wk >= 1: no game was played, so no color was allocated.
            gathered[year].append((rnd, w, b, wp, bp, wk >= 1))

    data = {}
    for year in [2021, 2023, 2025]:
        names = sorted(names_by_year[year])
        index = {name: t for t, name in enumerate(names)}
        boards = collections.defaultdict(list)
        for rnd, w, b, wp, bp, walkover in gathered[year]:
            boards[rnd].append((index[w], index[b], wp, bp, walkover))
        rounds = [sorted(boards[rnd]) for rnd in range(1, ROUNDS + 1)]
        data[year] = (names, rounds)

    if DATA_VERIFY:
        print('=' * 66)
        print('Verifying dataset:')
        print('=' * 66)
        n1, n3, n5 = len(data[2021][0]), len(data[2023][0]), len(data[2025][0])
        assert n1 == 108 and n3 == 114 and n5 == 116
        print(f'#Players (21/23/25): {n1}/{n3}/{n5}  -> OKAY')

        # https://www.365chess.com/tournaments/fide_grand_swiss_2021_2021/44656/?p=1&start=300
        ivic_idx_2021 = data[2021][0].index('Ivic, V')
        zhou_idx_2021 = data[2021][0].index('Zhou, J')
        assert (ivic_idx_2021, zhou_idx_2021, 0.5, 0.5, False) in data[2021][1][6]
        print('2021, R7, Ivic vs. Zhou, 1/2-1/2, B90 Sicilian, Najdorf  -> OKAY')
        # https://www.365chess.com/tournaments/fide_grand_swiss_2023_2023/46002/?p=1&start=400
        giri_idx_2023 = data[2023][0].index('Giri, A')
        mamedov_idx_2023 = data[2023][0].index('Mamedov, R')
        assert (giri_idx_2023, mamedov_idx_2023, 1, 0, False) in data[2023][1][8]
        print('2023, R9, Giri vs. Mamedov, 1-0, E90 King\'s Indian, 5.Nf3  -> OKAY')
        # https://en.wikipedia.org/wiki/FIDE_Grand_Swiss_Tournament_2023
        fier_idx_2023 = data[2023][0].index('Fier, A')
        kollars_idx_2023 = data[2023][0].index('Kollars, D')
        assert (fier_idx_2023, kollars_idx_2023, 1, 0, True) in data[2023][1][9]
        print('2023, R10, Fier vs. Kollars, 1-0, WALKOVER  -> OKAY')
        amar_idx_2023 = data[2023][0].index('Amar, E')
        assert (kollars_idx_2023, amar_idx_2023, 0, 0, True) in data[2023][1][10]
        print('2023, R11, Kollars vs. Amar, 0-0, WALKOVER  -> OKAY')
        # https://www.365chess.com/tournaments/FIDE_Grand_Swiss_2025_2025/47285
        liang_idx_2025 = data[2025][0].index('Liang, A')
        salem_idx_2025 = data[2025][0].index('Salem, A')
        assert (liang_idx_2025, salem_idx_2025, 1, 0, False) in data[2025][1][7]
        print('2025, R8, Liang vs. Salem, 1-0, A04 Reti opening  -> OKAY')
        print()

    return data


def build_states(n, rounds):
    scores = [0] * n
    net = [0] * n  # number of games played as white minus as black
    last = [0] * n  # color in the most recent game, +1 white -1 black
    same = [False] * n  # whether the two most recent games had the same color
    played = set()  # played pairs
    states = []

    def due_of(i):
        if net[i] > 0:
            return -1  # has had more white, now due black
        if net[i] < 0:
            return 1  # has had more black, now due white
        if last[i] != 0:
            return -last[i]
        return 0

    for boards in rounds:
        absolute = [abs(net[i]) >= 2 or same[i] for i in range(n)]  # absolute color preference
        due = [due_of(i) for i in range(n)]
        states.append((list(scores), due, set(played), absolute))
        for (w, b, wp, bp, walkover) in boards:
            played.add((min(w, b), max(w, b)))
            scores[w] += wp
            scores[b] += bp
            if walkover:
                continue  # a walkover allocates no color
            net[w] += 1
            net[b] -= 1
            same[w] = last[w] == 1
            same[b] = last[b] == -1
            last[w] = 1
            last[b] = -1

    return states


def sign(h):
    return 0 if h == 0 else (1 if h > 0 else -1)


def color_weight(due, i, j):
    return 1 if sign(due[i]) != 0 and sign(due[i]) == sign(due[j]) else 0


def build_graph(n, scores, due, played):
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    for i in range(n):
        for j in range(i + 1, n):
            if (i, j) in played:
                continue
            score_edge = abs(scores[i] - scores[j])
            graph.add_edge(i, j, a=score_edge, b=color_weight(due, i, j))
    return graph


def costs(graph, weight):
    matching = nx.min_weight_matching(graph, weight=weight)
    score_total = sum(graph[i][j]['a'] for i, j in matching)
    color_total = sum(graph[i][j]['b'] for i, j in matching)
    return smart_round(score_total), smart_round(color_total)


def endpoints(n, scores, due, played):
    graph = build_graph(n, scores, due, played)
    for i, j in graph.edges:
        graph[i][j]['w'] = BIG * graph[i][j]['a'] + graph[i][j]['b']
    score_first = costs(graph, 'w')
    for i, j in graph.edges:
        graph[i][j]['w'] = BIG * graph[i][j]['b'] + graph[i][j]['a']
    color_first = costs(graph, 'w')
    return score_first, color_first


def actual_metrics(scores, due, boards):
    score_total, color_total = 0, 0
    for (w, b, wp, bp, walkover) in boards:
        if walkover:  # not paired: no score cost and no color cost
            continue
        score_total += abs(scores[w] - scores[b])
        if due[w] != 1:
            color_total += 1
        if due[b] != -1:
            color_total += 1
    return smart_round(score_total), smart_round(color_total)


def matching_model(n, scores, due, played):
    edges = [(i, j) for i in range(n) for j in range(i + 1, n) if (i, j) not in played]
    model = gp.Model()
    model.Params.OutputFlag = 0
    z = {e: model.addVar(vtype=GRB.BINARY) for e in edges}
    for i in range(n):
        model.addConstr(quicksum(z[e] for e in edges if e[0] == i or e[1] == i) == 1)
    score_expr = quicksum(abs(scores[i] - scores[j]) * z[(i, j)] for (i, j) in edges)
    color_expr = quicksum(color_weight(due, i, j) * z[(i, j)] for (i, j) in edges)
    return model, z, edges, score_expr, color_expr


def realized(n, scores, due, edges, z, model):
    score_val = sum(abs(scores[i] - scores[j]) * int(round(z[(i, j)].X)) for (i, j) in edges)
    color_val = sum(color_weight(due, i, j) * int(round(z[(i, j)].X)) for (i, j) in edges)
    return smart_round(score_val), smart_round(color_val)


def min_color(n, scores, due, played, cap_score):
    model, z, edges, score_expr, color_expr = matching_model(n, scores, due, played)
    model.addConstr(score_expr <= cap_score + 1e-6)
    model.setObjective(color_expr, GRB.MINIMIZE)
    model.optimize()
    return realized(n, scores, due, edges, z, model)


def best_within(n, scores, due, played, s_cap, c_cap):
    model, z, edges, score_expr, color_expr = matching_model(n, scores, due, played)
    model.addConstr(score_expr <= s_cap + 1e-6)
    model.addConstr(color_expr <= c_cap + 1e-6)
    model.setObjective(score_expr + color_expr, GRB.MINIMIZE)
    model.optimize()
    return realized(n, scores, due, edges, z, model)


def classify(n, scores, due, played, score_first, color_first, official):
    if official == score_first:
        return 'SF'
    if official == color_first:
        return 'CF'
    best = best_within(n, scores, due, played, official[0], official[1])
    if best[0] < official[0] or best[1] < official[1]:
        return 'D'
    return 'I'


def full_front(n, scores, due, played, score_first, color_first):
    s_min, _ = score_first
    s_max, _ = color_first
    candidate = {score_first[0]: score_first[1], color_first[0]: color_first[1]}
    for k in range(1, int(s_max - s_min)):
        s, c = min_color(n, scores, due, played, s_min + k)
        candidate[s] = min(candidate.get(s, c), c)
    front = []
    for s, c in sorted(candidate.items()):
        if not front or c < front[-1][1]:
            front.append((s, c))
    return front


def is_dominated(front, official):
    o_s, o_c = official
    for s, c in front:
        if s <= o_s + 1e-6 and c <= o_c + 1e-6 and (s < o_s - 1e-6 or c < o_c - 1e-6):
            return True
    return False


def nearest_point(front, official):
    return min(front, key=lambda p: math.hypot(p[0] - official[0], p[1] - official[1]))


def tight_instance(n):
    assert n % 4 == 0
    q = n // 2
    scores = [1] * q + [0] * q
    due = [-1] * q + [1] * q  # winners due black, losers due white
    return scores, due, {(i, q + i) for i in range(q)}  # first-round pairs have already met


def front_summary(front):
    k = len(front)
    cen_s = sum(p[0] for p in front) / k
    cen_c = sum(p[1] for p in front) / k
    return k, cen_s, cen_c, math.hypot(cen_s, cen_c)


def table_header(year):
    print('=' * 102)
    print('FIDE Grand Swiss %d' % year)
    print('=' * 102)
    print('%3s | %8s | %8s | %5s | %15s | %6s | %9s | %7s | %6s | %6s | %7s' %
          ('R', 'SF', 'CF', '#Pts', 'Centroid (S,C)', 'Dist',
           'Official', 'Status', 'EndT', 'ClsfT', 'FrontT'))
    print('-' * 102)


def table_row(row):
    (rnd, front, score_first, color_first, official,
     k, cen_s, cen_c, dist, status, time_end, time_class, time_front) = row
    centroid = '(%5.2f, %5.2f)' % (cen_s, cen_c)
    return '%3d | %8s | %8s | %5d | %15s | %6.2f | %9s | %7s | %6.2f | %6.2f | %7.2f' % (
        rnd, str(score_first), str(color_first), k, centroid,
        dist, str(official), status, time_end, time_class, time_front)


def edition_analysis(year, data):
    names, rounds = data[year]
    n = len(names)
    states = build_states(n, rounds)
    table_header(year)
    out = []
    checks = []
    for rnd in range(2, ROUNDS + 1):
        scores, due, played, absolute = states[rnd - 1]
        official = actual_metrics(scores, due, rounds[rnd - 1])
        absent = {i for (w, b, _, _, walkover) in rounds[rnd - 1] if walkover for i in (w, b)}
        active = [i for i in range(len(names)) if i not in absent]
        new = {i: k for k, i in enumerate(active)}
        n = len(active)
        scores = [scores[i] for i in active]
        due = [due[i] for i in active]
        played = {(new[i], new[j]) for (i, j) in played if i in new and j in new}
        time_end = time.perf_counter()
        score_first, color_first = endpoints(n, scores, due, played)
        time_end = time.perf_counter() - time_end
        time_class = time.perf_counter()
        status = classify(n, scores, due, played, score_first, color_first, official)
        time_class = time.perf_counter() - time_class + time_end
        time_front = time.perf_counter()
        front = full_front(n, scores, due, played, score_first, color_first)
        time_front = time.perf_counter() - time_front + time_end
        k, cen_s, cen_c, dist = front_summary(front)
        row = (rnd, front, score_first, color_first, official,
               k, cen_s, cen_c, dist, status, time_end, time_class, time_front)
        out.append(row)
        print(table_row(row), flush=True)
    
        # extra check: two players with the same absolute color preference must not meet,
        # except that in the last round players with more than half of the points are exempt
        strict = [k for k, i in enumerate(active)
                  if absolute[i] and not (rnd == ROUNDS and scores[k] > (ROUNDS - 1) / 2)]
        barred = {(i, j) for i in strict for j in strict if i < j and due[i] == due[j]}
        for (w, b, _, _, walkover) in rounds[rnd - 1]:  # the official pairing obeys the rule
            assert walkover or tuple(sorted((new[w], new[b]))) not in barred
        sf, cf = endpoints(n, scores, due, played | barred)
        status_rule = classify(n, scores, due, played | barred, sf, cf, official)
        front_rule = full_front(n, scores, due, played | barred, sf, cf)
        checks.append((rnd, official, status, status_rule, front, front_rule))
    print()

    print('With the absolute color rule, %d' % year)
    for rnd, official, status, status_rule, front, front_rule in checks:
        print('R%2d: official %s, status %s -> %s, front %s' % (
            rnd, official, status, status_rule,
            'unchanged' if front_rule == front else 'changes to %s' % front_rule))
        if status == 'D':
            print('     without the rule, dominated by %s' % [
                p for p in front if p[0] <= official[0] and p[1] <= official[1]])
    print()
    return n, out


def plot_edition(year, out, path):
    fig, ax = plt.subplots(figsize=(6.8, 4.5))
    for k, row in enumerate(out):
        rnd, front = row[0], row[1]
        xs = [p[0] for p in front]
        ys = [p[1] for p in front]
        ax.plot(xs, ys, marker='o', markersize=4.5, linewidth=1.4,
                color=ROUND_PALETTE[k], label='R%d' % rnd)
    star_labeled = False
    line_labeled = False
    for row in out:
        front, official = row[1], row[4]
        if is_dominated(front, official):
            nearest = nearest_point(front, official)
            ax.plot([official[0], nearest[0]], [official[1], nearest[1]],
                    linestyle='--', color='black', linewidth=1.0, zorder=5,
                    label=None if line_labeled else 'Nearest efficient point')
            line_labeled = True
            ax.scatter([official[0]], [official[1]], marker='*', s=260,
                       facecolor='black', edgecolor='white', linewidth=0.5, zorder=6,
                       label=None if star_labeled else 'Dominated official pairing')
            star_labeled = True
    ax.set_xlabel('Score cost ' + r'$S$')
    ax.set_ylabel('Color cost ' + r'$C$')
    ax.set_title('FIDE Grand Swiss Tournament %d' % year)
    ax.legend(title='Round', ncol=2, fontsize=8, title_fontsize=9)
    sns.despine(ax=ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    years = [2021, 2023, 2025]
    data = load_all()
    tally = collections.Counter()
    edition = {}

    for year in years:
        n, out = edition_analysis(year, data)
        edition[year] = out
        for row in out:
            tally[row[9]] += 1
    print('Tally over 30 analyzed rounds: %s\n' % dict(tally))

    print('Tight worst-case bound on synthetic all-white-win tournaments')
    for n in [8, 12, 16]:
        scores, due, played = tight_instance(n)
        score_first, color_first = endpoints(n, scores, due, played)
        assert score_first == (0, n // 2), score_first
        assert color_first == (n / 2, 0), color_first
        front = full_front(n, scores, due, played, score_first, color_first)
        expected = [(2 * t, n // 2 - 2 * t) for t in range(n // 4 + 1)]
        assert front == expected, (front, expected)
        print('n = %2d: score-first %s, color-first %s' % (n, score_first, color_first))
        print('        front %s' % front)
    print('The worst-case color cost n/2 and the sharp front are verified.')
    print()

    here = os.path.dirname(os.path.abspath(__file__))
    for year in years:
        plot_edition(year, edition[year], os.path.join(here, 'figure_front_%d.pdf' % year))
    print('Figures written: figure_front_2021.pdf, figure_front_2023.pdf,')
    print('and figure_front_2025.pdf.')


if __name__ == '__main__':
    main()
