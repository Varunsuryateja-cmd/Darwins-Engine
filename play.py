from vm import VM
from genome import Program, Loop, Swap, Const

p = Program((Loop(3, (Swap(Const(0), Const(1)),)),))
r = VM().run(p, [1, 2, 3, 4, 5, 6])
print(r.array, r.ops)

from programs import bubble
r2 = VM().run(bubble(), [3, 1, 2, 6, 5, 4])
print(r2.array, r2.ops)

from programs import bubble
r3 = VM().run(bubble(5, 8), [8, 3, 5, 1, 9, 2])
print(r3.array, r3.ops, r3.soft_faults)

r4 = VM(oob_policy="terminate").run(bubble(5, 8), [8, 3, 5, 1, 9, 2])
print(r4.status, r4.ops)