# B's draw steps, one A draw per A variant: links_mdm4's SWEEP mode with the A draws cached across arms. An arm is "512:<f>", whose
# "temperature" field f is stage B's draw steps, plus 1000 when stage A draws with the link logic enforced (links_consistent.draw).
# SWEEP=512:16,512:8,...,512:1016: A plain at T 1 / B 16, 8 steps; A consistent / B 16. Same env as scratchpad/sweepB.sh.
import links_mdm4 as M, links_diag, links_consistent as C

cache, cur = {}, [256, False]
draw_a = M.draw


def draw(e, tk, pl, steps, temp, seed, bias):
    cur[0], cur[1] = int(temp) % 1000, int(temp) >= 1000  # the arm's B steps, and whether A is consistent
    k = (seed, steps, bias, cur[1])
    if k not in cache:
        if cur[1]:
            st = []
            cache[k] = C.draw(e, tk, pl, steps=steps, temp=1.0, seed=seed, bias=bias, stats=st)
            print(f"consistent draw, seed {seed}: links {st[0][0]}, forced to cut {st[0][1]}, forced to join {st[0][2]}", flush=True)
        else:
            cache[k] = draw_a(e, tk, pl, steps=steps, temp=1.0, seed=seed, bias=bias)
    return cache[k]


draw_c = links_diag.draw_c
M.draw = draw
links_diag.draw_c = lambda *a, **k: draw_c(*a, steps=cur[0], **k)
M.train()
